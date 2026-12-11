// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "nnue.h"

#include <cstring>
#include <fstream>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <memory>

namespace rizoma::nnue {

const Network* Net = nullptr;
OutputOverride Override;

namespace {

std::unique_ptr<Network> Storage;
std::string LoadedPath = "none";

struct Header {
    char magic[4];  // "RZNN"
    std::uint32_t version, inputs, hidden, qa, qb, scale;
};

}  // namespace

const std::string& loaded_path() { return LoadedPath; }

bool load(const std::string& path, std::string& err) {
    Override.active = false;
    if (path.empty() || path == "none" || path == "<empty>") {
        Net = nullptr;
        LoadedPath = "none";
        return true;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "arquivo nao encontrado: " + path;
        return false;
    }
    Header h{};
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || std::memcmp(h.magic, "RZNN", 4) != 0 || h.version != 1) {
        err = "formato desconhecido (esperado RZNN versao 1): " + path;
        return false;
    }
    if (h.inputs != INPUTS || h.hidden == 0 || h.hidden > MAX_HIDDEN || h.hidden % 32 != 0 || h.qa != QA ||
        h.qb != QB || h.scale != SCALE) {
        err = "rede incompativel com este motor (entradas " + std::to_string(h.inputs) + ", ocultos " +
              std::to_string(h.hidden) + ", QA " + std::to_string(h.qa) + ", QB " + std::to_string(h.qb) +
              "); exporte de novo com: python train/export.py runs/f1/ultimo.pt rizoma.nnue";
        return false;
    }
    const int H = int(h.hidden);
    auto net = std::make_unique<Network>();
    net->hidden = H;
    in.read(reinterpret_cast<char*>(net->ft_w), std::streamsize(INPUTS) * H * 2);
    in.read(reinterpret_cast<char*>(net->ft_b), std::streamsize(H) * 2);
    in.read(reinterpret_cast<char*>(net->out_w), std::streamsize(2) * H * 2);
    in.read(reinterpret_cast<char*>(&net->out_b), sizeof(net->out_b));
    if (!in) {
        err = "arquivo truncado: " + path;
        return false;
    }
    Net = nullptr;
    Storage = std::move(net);
    Net = Storage.get();
    LoadedPath = path;
    return true;
}

void refresh(Accumulator& a, const Piece board[64]) {
    for (int persp = 0; persp < 2; ++persp) std::memcpy(a.v[persp], Net->ft_b, std::size_t(Net->hidden) * 2);
    for (int s = 0; s < 64; ++s)
        if (board[s] != NO_PIECE) add_piece(a, board[s], s);
}

void update(Accumulator& dst, const Accumulator& src, const Dirty& d) {
    const int H = Net->hidden;
    for (int persp = 0; persp < 2; ++persp) {
        std::int16_t* __restrict out = dst.v[persp];
        const std::int16_t* __restrict in = src.v[persp];
        const std::int16_t* a0 = Net->ft_w + d.add_f[0][persp] * H;
        const std::int16_t* s0 = Net->ft_w + d.sub_f[0][persp] * H;
        if (d.n_add == 1 && d.n_sub == 1) {  // lance comum
            for (int i = 0; i < H; ++i) out[i] = std::int16_t(in[i] + a0[i] - s0[i]);
        } else if (d.n_add == 1 && d.n_sub == 2) {  // captura, en passant, captura com promoção
            const std::int16_t* s1 = Net->ft_w + d.sub_f[1][persp] * H;
            for (int i = 0; i < H; ++i) out[i] = std::int16_t(in[i] + a0[i] - s0[i] - s1[i]);
        } else if (d.n_add == 2 && d.n_sub == 2) {  // roque
            const std::int16_t* a1 = Net->ft_w + d.add_f[1][persp] * H;
            const std::int16_t* s1 = Net->ft_w + d.sub_f[1][persp] * H;
            for (int i = 0; i < H; ++i) out[i] = std::int16_t(in[i] + a0[i] + a1[i] - s0[i] - s1[i]);
        } else {  // caso geral (não ocorre em lances legais, mas fica correto)
            for (int i = 0; i < H; ++i) out[i] = in[i];
            for (int k = 0; k < d.n_add; ++k) {
                const std::int16_t* w = Net->ft_w + d.add_f[k][persp] * H;
                for (int i = 0; i < H; ++i) out[i] = std::int16_t(out[i] + w[i]);
            }
            for (int k = 0; k < d.n_sub; ++k) {
                const std::int16_t* w = Net->ft_w + d.sub_f[k][persp] * H;
                for (int i = 0; i < H; ++i) out[i] = std::int16_t(out[i] - w[i]);
            }
        }
    }
}

int evaluate(const Accumulator& a, Color stm) {
#if defined(__AVX2__)
    const int H = Net->hidden;
    const std::int16_t* out_w = Net->out_w;
    std::int32_t out_b = Net->out_b;
    if (Override.active) {
        const int p = stm != Override.root;
        out_w = Override.w[p];
        out_b = Override.b[p];
    }
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
    __m256i sum = _mm256_setzero_si256();
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* acc = a.v[side == 0 ? stm : ~stm];
        const std::int16_t* w = out_w + side * H;
        for (int i = 0; i < H; i += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
            v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);  // CReLU entre 0 e QA
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(v, wv));
        }
    }
    // Cada uma das 8 faixas soma no máximo 2H/8 produtos (cabe em 32 bits); a soma das faixas
    // é feita em 64 bits, porque com 768 neurônios ou mais o total pode passar de 2^31.
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
    std::int64_t total = 0;
    for (int k = 0; k < 8; ++k) total += lanes[k];
    return int((total + out_b) * SCALE / (QA * QB));
#else
    return evaluate_scalar(a, stm);
#endif
}

int evaluate_scalar(const Accumulator& a, Color stm) {
    const int H = Net->hidden;
    const std::int16_t* us = a.v[stm];
    const std::int16_t* them = a.v[~stm];
    const std::int16_t* w = Net->out_w;
    std::int32_t out_b = Net->out_b;
    if (Override.active) {
        const int p = stm != Override.root;
        w = Override.w[p];
        out_b = Override.b[p];
    }
    std::int64_t sum = 0;
    for (int i = 0; i < H; ++i) {
        const std::int32_t c = us[i] < 0 ? 0 : (us[i] > QA ? QA : us[i]);
        sum += c * w[i];
    }
    for (int i = 0; i < H; ++i) {
        const std::int32_t c = them[i] < 0 ? 0 : (them[i] > QA ? QA : them[i]);
        sum += c * w[H + i];
    }
    return int((sum + out_b) * SCALE / (QA * QB));
}

}  // namespace rizoma::nnue
