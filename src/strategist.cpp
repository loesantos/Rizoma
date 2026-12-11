// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Inferência do estrategista. Segue train/f2/models.py linha a linha; tests/check_strategist.py
// confere a saída contra o PyTorch.

#include "strategist.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define STRAT_AVX2 1
#endif

namespace rizoma::strat {

namespace {

constexpr int N_CODES = 13;
constexpr int SQ = 64;
constexpr int DIRS = 8;

const int RayDirs[DIRS][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
const int KnightDirs[DIRS][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};

// Camada linear com a matriz transposta: w[entrada * n_out + saída].
// Quando n_out é múltiplo de 16, os pesos também são guardados em painéis de 16 colunas
// (packed[painel][entrada][16]), lidos em sequência pelo núcleo AVX2.
constexpr int PANEL = 16;
struct Linear {
    int n_in = 0, n_out = 0;
    std::vector<float> w, b;
    std::vector<float> packed;
    void pack() {
        if (n_out % PANEL) return;
        packed.resize(w.size());
        size_t k = 0;
        for (int j = 0; j < n_out; j += PANEL)
            for (int i = 0; i < n_in; ++i)
                for (int c = 0; c < PANEL; ++c) packed[k++] = w[size_t(i) * n_out + j + c];
    }
};

struct Norm {
    std::vector<float> w, b;
};

struct Block {
    bool stream = false;
    // escoamento
    Norm ln;
    Linear inject, gate, knight, collide0, collide2;
    // atenção
    Norm ln1, ln2;
    Linear qkv, proj, mlp0, mlp2;
    std::vector<float> pos_bias;  // [cabeça][64][64]
};

struct Model {
    int dim = 0, heads = 0, ray_ch = 0, knight_ch = 0, steps = 0, mlp_mult = 0;
    std::string layout;
    std::vector<float> embed, pos;
    std::vector<Block> blocks;
    Norm ln_out;
    Linear value0, value2, pq, pk;
    int ray_src[SQ][DIRS], knight_src[SQ][DIRS];  // casa de origem em cada direção (-1 = fora)
    long long params = 0;
};

std::unique_ptr<Model> Net;
std::string LoadedPath;

void source_index(const int dirs[DIRS][2], int idx[SQ][DIRS]) {
    for (int y = 0; y < SQ; ++y)
        for (int d = 0; d < DIRS; ++d) {
            const int sf = (y % 8) - dirs[d][0], sr = (y / 8) - dirs[d][1];
            idx[y][d] = (sf >= 0 && sf < 8 && sr >= 0 && sr < 8) ? sr * 8 + sf : -1;
        }
}

// ---------------------------------------------------------------------------------------
// Leitura do arquivo
// ---------------------------------------------------------------------------------------

struct Reader {
    std::ifstream in;
    long long floats = 0;
    bool ok = true;
    std::uint32_t u32() {
        std::uint32_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 4);
        ok = ok && bool(in);
        return v;
    }
    void floats_into(std::vector<float>& v, size_t n) {
        v.resize(n);
        in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(float)));
        ok = ok && bool(in);
        floats += (long long)n;
    }
    void norm(Norm& n, int dim) {
        floats_into(n.w, dim);
        floats_into(n.b, dim);
    }
    void linear(Linear& l, int n_in, int n_out) {
        l.n_in = n_in;
        l.n_out = n_out;
        floats_into(l.w, size_t(n_in) * n_out);
        floats_into(l.b, n_out);
        l.pack();
    }
};

// ---------------------------------------------------------------------------------------
// Operações (x tem 64 linhas; cada linha é o vetor de uma casa)
// ---------------------------------------------------------------------------------------

#ifdef STRAT_AVX2
// Núcleo de R linhas x 16 colunas: 2R acumuladores em registradores, um painel de pesos
// contíguo e um valor de entrada difundido por linha a cada passo.
template <int R>
inline void kernel(const float* x, int n_in, const float* panel, const float* bias, float* y, int n_out) {
    __m256 acc[R][2];
    const __m256 b0 = _mm256_loadu_ps(bias), b1 = _mm256_loadu_ps(bias + 8);
    for (int r = 0; r < R; ++r) {
        acc[r][0] = b0;
        acc[r][1] = b1;
    }
    for (int i = 0; i < n_in; ++i) {
        const __m256 w0 = _mm256_loadu_ps(panel + i * PANEL);
        const __m256 w1 = _mm256_loadu_ps(panel + i * PANEL + 8);
        for (int r = 0; r < R; ++r) {
            const __m256 a = _mm256_broadcast_ss(x + size_t(r) * n_in + i);
            acc[r][0] = _mm256_fmadd_ps(a, w0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(a, w1, acc[r][1]);
        }
    }
    for (int r = 0; r < R; ++r) {
        _mm256_storeu_ps(y + size_t(r) * n_out, acc[r][0]);
        _mm256_storeu_ps(y + size_t(r) * n_out + 8, acc[r][1]);
    }
}

void linear_avx2(const Linear& l, const float* x, int rows, float* y) {
    const int n_in = l.n_in, n_out = l.n_out;
    for (int j = 0; j < n_out; j += PANEL) {
        const float* panel = l.packed.data() + size_t(j) * n_in;
        const float* bias = l.b.data() + j;
        int r = 0;
        for (; r + 6 <= rows; r += 6) kernel<6>(x + size_t(r) * n_in, n_in, panel, bias, y + size_t(r) * n_out + j, n_out);
        switch (rows - r) {
            case 5: kernel<5>(x + size_t(r) * n_in, n_in, panel, bias, y + size_t(r) * n_out + j, n_out); break;
            case 4: kernel<4>(x + size_t(r) * n_in, n_in, panel, bias, y + size_t(r) * n_out + j, n_out); break;
            case 3: kernel<3>(x + size_t(r) * n_in, n_in, panel, bias, y + size_t(r) * n_out + j, n_out); break;
            case 2: kernel<2>(x + size_t(r) * n_in, n_in, panel, bias, y + size_t(r) * n_out + j, n_out); break;
            case 1: kernel<1>(x + size_t(r) * n_in, n_in, panel, bias, y + size_t(r) * n_out + j, n_out); break;
            default: break;
        }
    }
}
#endif

void linear(const Linear& l, const float* x, int rows, float* y) {
#ifdef STRAT_AVX2
    if (!l.packed.empty()) {
        linear_avx2(l, x, rows, y);
        return;
    }
#endif
    const int n_in = l.n_in, n_out = l.n_out;
    for (int r = 0; r < rows; ++r) {
        float* __restrict yr = y + size_t(r) * n_out;
        const float* xr = x + size_t(r) * n_in;
        std::memcpy(yr, l.b.data(), sizeof(float) * n_out);
        for (int i = 0; i < n_in; ++i) {
            const float a = xr[i];
            const float* __restrict wi = l.w.data() + size_t(i) * n_out;
            for (int o = 0; o < n_out; ++o) yr[o] += a * wi[o];
        }
    }
}

void layer_norm(const Norm& n, const float* x, int rows, int dim, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + size_t(r) * dim;
        float* yr = y + size_t(r) * dim;
        float mean = 0.0f;
        for (int i = 0; i < dim; ++i) mean += xr[i];
        mean /= float(dim);
        float var = 0.0f;
        for (int i = 0; i < dim; ++i) var += (xr[i] - mean) * (xr[i] - mean);
        var /= float(dim);
        const float inv = 1.0f / std::sqrt(var + 1e-5f);
        for (int i = 0; i < dim; ++i) yr[i] = (xr[i] - mean) * inv * n.w[i] + n.b[i];
    }
}

// erf por aproximação racional (a mesma do Eigen), com erro da ordem de 1e-7 em float:
// só multiplicações e uma divisão, então o compilador vetoriza o laço.
inline float fast_erf(float x) {
    x = x < -4.0f ? -4.0f : (x > 4.0f ? 4.0f : x);
    const float x2 = x * x;
    float p = -2.72614225801306e-10f;
    p = p * x2 + 2.77068142495902e-08f;
    p = p * x2 + -2.10102402082508e-06f;
    p = p * x2 + -5.69250639462346e-05f;
    p = p * x2 + -7.34990630326855e-04f;
    p = p * x2 + -2.95459980854025e-03f;
    p = p * x2 + -1.60960333262415e-02f;
    float q = -1.45660718464996e-05f;
    q = q * x2 + -2.13374055278905e-04f;
    q = q * x2 + -1.68282697438203e-03f;
    q = q * x2 + -7.37332916720468e-03f;
    q = q * x2 + -1.42647390514189e-02f;
    return x * p / q;
}

void gelu(float* x, size_t n) {  // GELU exata (com erf), como nn.GELU()
    for (size_t i = 0; i < n; ++i) x[i] = 0.5f * x[i] * (1.0f + fast_erf(x[i] * 0.70710678118654752f));
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Bloco de escoamento: x += collide([raios, cavalos]).
void stream_block(const Model& m, const Block& b, float* x) {
    const int dim = m.dim, rc = m.ray_ch, kc = m.knight_ch;
    std::vector<float> h(SQ * dim), inj(SQ * DIRS * rc), gate(SQ * DIRS), kn(SQ * DIRS * kc);
    layer_norm(b.ln, x, SQ, dim, h.data());
    linear(b.inject, h.data(), SQ, inj.data());
    linear(b.gate, h.data(), SQ, gate.data());
    linear(b.knight, h.data(), SQ, kn.data());
    for (float& g : gate) g = sigmoid(g);

    // f <- desloca(injeção + transmissão * f), repetido `steps` vezes
    std::vector<float> f(SQ * DIRS * rc, 0.0f), tmp(SQ * DIRS * rc);
    for (int s = 0; s < m.steps; ++s) {
        for (int y = 0; y < SQ; ++y)
            for (int d = 0; d < DIRS; ++d) {
                const float g = gate[y * DIRS + d];
                const float* iy = &inj[(y * DIRS + d) * rc];
                const float* fy = &f[(y * DIRS + d) * rc];
                float* ty = &tmp[(y * DIRS + d) * rc];
                for (int c = 0; c < rc; ++c) ty[c] = iy[c] + g * fy[c];
            }
        for (int y = 0; y < SQ; ++y)
            for (int d = 0; d < DIRS; ++d) {
                const int src = m.ray_src[y][d];
                float* fy = &f[(y * DIRS + d) * rc];
                if (src < 0) std::fill(fy, fy + rc, 0.0f);
                else std::memcpy(fy, &tmp[(src * DIRS + d) * rc], sizeof(float) * rc);
            }
    }

    // colisão: concatena o que chegou pelos raios e pelos saltos de cavalo
    const int cin = DIRS * (rc + kc);
    std::vector<float> cat(SQ * cin);
    for (int y = 0; y < SQ; ++y) {
        float* cy = &cat[y * cin];
        std::memcpy(cy, &f[y * DIRS * rc], sizeof(float) * DIRS * rc);
        for (int d = 0; d < DIRS; ++d) {
            const int src = m.knight_src[y][d];
            float* dst = cy + DIRS * rc + d * kc;
            if (src < 0) std::fill(dst, dst + kc, 0.0f);
            else std::memcpy(dst, &kn[(src * DIRS + d) * kc], sizeof(float) * kc);
        }
    }
    std::vector<float> mid(SQ * b.collide0.n_out), out(SQ * dim);
    linear(b.collide0, cat.data(), SQ, mid.data());
    gelu(mid.data(), mid.size());
    linear(b.collide2, mid.data(), SQ, out.data());
    for (int i = 0; i < SQ * dim; ++i) x[i] += out[i];
}

// Bloco de atenção (pré-normalização) com viés por par de casas.
void attention_block(const Model& m, const Block& b, float* x) {
    const int dim = m.dim, H = m.heads, hd = dim / H;
    std::vector<float> h(SQ * dim), qkv(SQ * 3 * dim), y(SQ * dim), out(SQ * dim);
    layer_norm(b.ln1, x, SQ, dim, h.data());
    linear(b.qkv, h.data(), SQ, qkv.data());
    const float scale = 1.0f / std::sqrt(float(hd));
    float p[SQ];
    std::vector<float> kt(size_t(hd) * SQ);  // chaves da cabeça, transpostas: kt[c][j]
    for (int head = 0; head < H; ++head) {
        const float* bias = &b.pos_bias[size_t(head) * SQ * SQ];
        for (int j = 0; j < SQ; ++j)
            for (int c = 0; c < hd; ++c) kt[size_t(c) * SQ + j] = qkv[j * 3 * dim + 1 * dim + head * hd + c];
        for (int i = 0; i < SQ; ++i) {
            const float* q = &qkv[i * 3 * dim + 0 * dim + head * hd];
            float s[SQ] = {};
            for (int c = 0; c < hd; ++c) {  // laço interno sobre j: vetorizável
                const float qc = q[c];
                const float* kc = &kt[size_t(c) * SQ];
                for (int j = 0; j < SQ; ++j) s[j] += qc * kc[j];
            }
            float mx = -1e30f;
            for (int j = 0; j < SQ; ++j) {
                p[j] = s[j] * scale + bias[i * SQ + j];
                mx = std::max(mx, p[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < SQ; ++j) sum += (p[j] = std::exp(p[j] - mx));
            const float inv = 1.0f / sum;
            float* yi = &y[i * dim + head * hd];
            std::fill(yi, yi + hd, 0.0f);
            for (int j = 0; j < SQ; ++j) {
                const float* v = &qkv[j * 3 * dim + 2 * dim + head * hd];
                const float w = p[j] * inv;
                for (int c = 0; c < hd; ++c) yi[c] += w * v[c];
            }
        }
    }
    linear(b.proj, y.data(), SQ, out.data());
    for (int i = 0; i < SQ * dim; ++i) x[i] += out[i];

    std::vector<float> mid(SQ * b.mlp0.n_out);
    layer_norm(b.ln2, x, SQ, dim, h.data());
    linear(b.mlp0, h.data(), SQ, mid.data());
    gelu(mid.data(), mid.size());
    linear(b.mlp2, mid.data(), SQ, out.data());
    for (int i = 0; i < SQ * dim; ++i) x[i] += out[i];
}

// Índice da política: origem*64 + destino, no referencial de quem joga.
int policy_index(Move mv, Color stm) {
    int from = from_sq(mv), to = to_sq(mv);
    if (stm == BLACK) {
        from ^= 56;
        to ^= 56;
    }
    return from * 64 + to;
}

}  // namespace

bool load(const std::string& path, std::string& err) {
    if (path.empty() || path == "none") {
        Net.reset();
        LoadedPath.clear();
        return true;
    }
    Reader r;
    r.in.open(path, std::ios::binary);
    if (!r.in) {
        err = "nao foi possivel abrir " + path;
        return false;
    }
    char magic[4];
    r.in.read(magic, 4);
    if (!r.in || std::memcmp(magic, "RZST", 4) != 0) {
        err = path + " nao e um arquivo de estrategista (RZST)";
        return false;
    }
    auto m = std::make_unique<Model>();
    const std::uint32_t version = r.u32();
    m->dim = int(r.u32());
    m->heads = int(r.u32());
    m->ray_ch = int(r.u32());
    m->knight_ch = int(r.u32());
    m->steps = int(r.u32());
    m->mlp_mult = int(r.u32());
    const int n_blocks = int(r.u32());
    if (!r.ok || version != 1 || m->dim <= 0 || m->dim > 1024 || m->heads <= 0 || m->dim % m->heads ||
        n_blocks <= 0 || n_blocks > 64 || m->steps <= 0 || m->steps > 16) {
        err = path + ": cabecalho invalido";
        return false;
    }
    m->layout.resize(size_t(n_blocks));
    r.in.read(m->layout.data(), n_blocks);

    const int D = m->dim, rc = m->ray_ch, kc = m->knight_ch;
    r.floats_into(m->embed, size_t(N_CODES) * D);
    r.floats_into(m->pos, size_t(SQ) * D);
    for (char kind : m->layout) {
        Block b;
        if (kind == 'S') {
            b.stream = true;
            r.norm(b.ln, D);
            r.linear(b.inject, D, DIRS * rc);
            r.linear(b.gate, D, DIRS);
            r.linear(b.knight, D, DIRS * kc);
            r.linear(b.collide0, DIRS * (rc + kc), 2 * D);
            r.linear(b.collide2, 2 * D, D);
        } else if (kind == 'A') {
            r.norm(b.ln1, D);
            r.norm(b.ln2, D);
            r.linear(b.qkv, D, 3 * D);
            r.linear(b.proj, D, D);
            r.linear(b.mlp0, D, m->mlp_mult * D);
            r.linear(b.mlp2, m->mlp_mult * D, D);
            r.floats_into(b.pos_bias, size_t(m->heads) * SQ * SQ);
        } else {
            err = path + ": layout invalido";
            return false;
        }
        m->blocks.push_back(std::move(b));
    }
    r.norm(m->ln_out, D);
    r.linear(m->value0, D, D);
    r.linear(m->value2, D, 1);
    r.linear(m->pq, D, D);
    r.linear(m->pk, D, D);
    char tail[4] = {0, 0, 0, 0};
    r.in.read(tail, 4);
    if (!r.ok || !r.in || std::memcmp(tail, "FIM!", 4) != 0) {
        err = path + ": arquivo truncado ou de outra versao";
        return false;
    }
    m->params = r.floats;
    source_index(RayDirs, m->ray_src);
    source_index(KnightDirs, m->knight_src);
    Net = std::move(m);
    LoadedPath = path;
    return true;
}

bool enabled() { return Net != nullptr; }
const std::string& loaded_path() { return LoadedPath; }

std::string describe() {
    if (!Net) return "nenhum";
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s, dim %d, %.2f M parametros", Net->layout.c_str(), Net->dim,
                  double(Net->params) / 1e6);
    return buf;
}

void evaluate(const Position& pos, const MoveList& moves, Output& out) {
    const Model& m = *Net;
    const int D = m.dim;
    const Color stm = pos.stm;

    // fichas: 0..5 minhas peças, 6..11 do adversário, 12 vazia; tabuleiro espelhado se as pretas jogam
    std::vector<float> x(SQ * D);
    for (int sq = 0; sq < SQ; ++sq) {
        const Piece p = pos.board[sq];
        const int code = p == NO_PIECE ? 12 : (color_of(p) == stm ? type_of(p) : 6 + type_of(p));
        const int rel = stm == WHITE ? sq : sq ^ 56;
        float* xr = &x[rel * D];
        const float* e = &m.embed[code * D];
        const float* ps = &m.pos[rel * D];
        for (int i = 0; i < D; ++i) xr[i] = e[i] + ps[i];
    }
    for (const Block& b : m.blocks) {
        if (b.stream) stream_block(m, b, x.data());
        else attention_block(m, b, x.data());
    }
    std::vector<float> h(SQ * D);
    layer_norm(m.ln_out, x.data(), SQ, D, h.data());

    // valor: média das casas -> MLP -> logit
    std::vector<float> mean(D, 0.0f), v1(D);
    for (int s = 0; s < SQ; ++s)
        for (int i = 0; i < D; ++i) mean[i] += h[s * D + i];
    for (float& v : mean) v /= float(SQ);
    out.n_features = std::min(D, 1024);
    std::copy(mean.begin(), mean.begin() + out.n_features, out.features);
    linear(m.value0, mean.data(), 1, v1.data());
    gelu(v1.data(), v1.size());
    linear(m.value2, v1.data(), 1, &out.value);

    // política: <q(origem), k(destino)> / sqrt(dim), só para os lances pedidos
    std::vector<float> q(SQ * D), k(SQ * D);
    linear(m.pq, h.data(), SQ, q.data());
    linear(m.pk, h.data(), SQ, k.data());
    const float scale = 1.0f / std::sqrt(float(D));
    float mx = -1e30f;
    for (int i = 0; i < moves.size; ++i) {
        const int idx = policy_index(moves.moves[i], stm);
        const float* qi = &q[(idx / 64) * D];
        const float* ki = &k[(idx % 64) * D];
        float s = 0.0f;
        for (int c = 0; c < D; ++c) s += qi[c] * ki[c];
        out.logits[i] = s * scale;
        mx = std::max(mx, out.logits[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < moves.size; ++i) sum += (out.priors[i] = std::exp(out.logits[i] - mx));
    for (int i = 0; i < moves.size; ++i) out.priors[i] /= sum;
}

}  // namespace rizoma::strat
