// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "hyper.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#include "nnue.h"

namespace rizoma::hyper {

namespace {

struct Hyper {
    int h2 = 0, rank = 0, ctx_dim = 0, mlp = 0;
    std::uint32_t checksum = 0;
    std::vector<float> dw, db;    // [2][h2], [2]
    std::vector<float> w1, b1;    // [ctx][mlp] (transposta), [mlp]
    std::vector<float> w2, b2;    // [mlp][2(R+1)] (transposta), [2(R+1)]
    std::vector<float> U;         // [2][R][h2]
};

std::unique_ptr<Hyper> H;
std::string LoadedPath;

std::uint32_t out_checksum() {
    std::uint64_t s = 0;
    for (int i = 0; i < 2 * nnue::Net->hidden; ++i) s += std::uint16_t(nnue::Net->out_w[i]);
    return std::uint32_t(s & 0xFFFFFFFFu);
}

}  // namespace

bool load(const std::string& path, std::string& err) {
    clear();
    if (path.empty() || path == "none") {
        H.reset();
        LoadedPath.clear();
        return true;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "nao foi possivel abrir " + path;
        return false;
    }
    char magic[4];
    std::uint32_t hdr[6];
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!in || std::memcmp(magic, "RZHY", 4) != 0 || hdr[0] != 1) {
        err = path + " nao e um arquivo de correcao (RZHY v1)";
        return false;
    }
    auto h = std::make_unique<Hyper>();
    h->h2 = int(hdr[1]);
    h->rank = int(hdr[2]);
    h->ctx_dim = int(hdr[3]);
    h->mlp = int(hdr[4]);
    h->checksum = hdr[5];
    if (h->h2 <= 0 || h->h2 > 2 * nnue::MAX_HIDDEN || h->rank < 0 || h->rank > 64 || h->ctx_dim > 1024 ||
        h->mlp > 1024) {
        err = path + ": cabecalho invalido";
        return false;
    }
    bool ok = true;
    auto rd = [&](std::vector<float>& v, size_t n) {
        v.resize(n);
        in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(float)));
        ok = ok && bool(in);
    };
    const size_t nz = size_t(2 * (h->rank + 1));
    rd(h->dw, size_t(2 * h->h2));
    rd(h->db, 2);
    if (h->rank > 0) {
        rd(h->w1, size_t(h->ctx_dim) * h->mlp);
        rd(h->b1, size_t(h->mlp));
        rd(h->w2, size_t(h->mlp) * nz);
        rd(h->b2, nz);
        rd(h->U, size_t(2) * h->rank * h->h2);
    }
    char tail[4] = {0, 0, 0, 0};
    in.read(tail, 4);
    if (!ok || !in || std::memcmp(tail, "FIM!", 4) != 0) {
        err = path + ": arquivo truncado ou de outra versao";
        return false;
    }
    H = std::move(h);
    LoadedPath = path;
    return true;
}

bool enabled() { return H != nullptr; }
bool needs_context() { return H && H->rank > 0; }
const std::string& loaded_path() { return LoadedPath; }

std::string describe() {
    if (!H) return "nenhuma";
    char buf[120];
    std::snprintf(buf, sizeof(buf), "posto %d%s", H->rank, H->rank ? " (usa o estrategista)" : " (fixa)");
    return buf;
}

bool apply(const float* ctx, int n, Color root, std::string& err) {
    clear();
    if (!H) return false;
    if (!nnue::enabled() || 2 * nnue::Net->hidden != H->h2 || out_checksum() != H->checksum) {
        err = "a correcao foi treinada para outra rede NNUE";
        return false;
    }
    const int R = H->rank, h2 = H->h2;
    std::vector<float> z(size_t(2 * (R + 1)), 0.0f);
    if (R > 0) {
        if (!ctx || n != H->ctx_dim) {
            err = "falta o contexto do estrategista";
            return false;
        }
        std::vector<float> mid(H->b1);
        for (int i = 0; i < H->ctx_dim; ++i)
            for (int j = 0; j < H->mlp; ++j) mid[size_t(j)] += ctx[i] * H->w1[size_t(i) * H->mlp + j];
        for (float& v : mid) v = 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f));
        z = H->b2;
        for (int j = 0; j < H->mlp; ++j)
            for (size_t k = 0; k < z.size(); ++k) z[k] += mid[size_t(j)] * H->w2[size_t(j) * z.size() + k];
    }
    nnue::OutputOverride& o = nnue::Override;
    const double qa = nnue::QA, qb = nnue::QB, limit = 4.0 * qb;
    for (int p = 0; p < 2; ++p) {
        const float* zp = &z[size_t(p * (R + 1))];
        for (int i = 0; i < h2; ++i) {
            double w = double(nnue::Net->out_w[i]) / qb + H->dw[size_t(p * h2 + i)];
            for (int r = 0; r < R; ++r) w += double(zp[r]) * H->U[(size_t(p) * R + r) * h2 + i];
            o.w[p][i] = std::int16_t(std::clamp(std::round(w * qb), -limit, limit));
        }
        const double b = double(nnue::Net->out_b) / (qa * qb) + H->db[size_t(p)] + (R > 0 ? zp[R] : 0.0f);
        o.b[p] = std::int32_t(std::lround(b * qa * qb));
    }
    o.root = root;
    o.active = true;
    return true;
}

void clear() { nnue::Override.active = false; }

}  // namespace rizoma::hyper
