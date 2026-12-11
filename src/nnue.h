// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Tático NNUE (fase F1): rede 768 -> H (x2 perspectivas) -> 1, com H = 256 ou 512.
//
// Entradas: 768 = 2 cores relativas x 6 tipos x 64 casas, vistas por cada jogador
// (para as pretas, o tabuleiro é espelhado na vertical). A primeira camada é mantida
// num acumulador atualizado lance a lance; a saída combina o acumulador de quem joga
// com o do adversário. Pesos inteiros: QA na primeira camada, QB na saída.
// O formato do arquivo é o mesmo escrito por train/export.py.

#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "types.h"

namespace rizoma::nnue {

constexpr int INPUTS = 768;
constexpr int MAX_HIDDEN = 1024;  // o tamanho real (múltiplo de 32) vem do arquivo da rede
// Escalas de quantização. Com QA = 510 e pesos da primeira camada limitados a 1,9,
// o acumulador int16 não transborda nem com 32 peças; com QB = 1024 e pesos de saída
// limitados a 4, a soma da saída cabe em int32 (2 x 512 x 510 x 4096 < 2^31).
constexpr int QA = 510;
constexpr int QB = 1024;
constexpr int SCALE = 400;  // centipeões por unidade de saída da rede

struct alignas(64) Accumulator {
    std::int16_t v[2][MAX_HIDDEN];  // [perspectiva][neurônio]; só os primeiros `hidden` são usados
    Accumulator() {}                // sem zerar: é sempre copiado ou recalculado antes do uso
};

struct alignas(64) Network {
    int hidden;
    std::int16_t ft_w[INPUTS * MAX_HIDDEN];  // [entrada][neurônio], com passo `hidden`
    std::int16_t ft_b[MAX_HIDDEN];
    std::int16_t out_w[2 * MAX_HIDDEN];  // primeiro quem joga (hidden valores), depois o adversário
    std::int32_t out_b;
};

extern const Network* Net;  // nullptr = sem rede (usa a avaliação clássica)

// Camada de saída trocada durante uma busca (fase F3): o estrategista olha a raiz e corrige os
// pesos de saída. Há um conjunto para as posições em que joga o mesmo lado da raiz e outro
// para as posições em que joga o adversário.
struct alignas(64) OutputOverride {
    bool active = false;
    Color root = WHITE;
    std::int16_t w[2][2 * MAX_HIDDEN];
    std::int32_t b[2];
};
extern OutputOverride Override;
inline bool enabled() { return Net != nullptr; }

// Carrega a rede; em caso de erro devolve false e explica em err. "none" desliga a rede.
bool load(const std::string& path, std::string& err);
const std::string& loaded_path();

inline int feature(Color perspective, Piece p, int sq) {
    const int rel = color_of(p) == perspective ? 0 : 1;
    const int s = perspective == WHITE ? sq : sq ^ 56;
    return (rel * 6 + type_of(p)) * 64 + s;
}

inline void add_piece(Accumulator& a, Piece p, int sq) {
    const int H = Net->hidden;
    for (int persp = 0; persp < 2; ++persp) {
        const std::int16_t* w = Net->ft_w + feature(Color(persp), p, sq) * H;
        for (int i = 0; i < H; ++i) a.v[persp][i] += w[i];
    }
}

inline void remove_piece(Accumulator& a, Piece p, int sq) {
    const int H = Net->hidden;
    for (int persp = 0; persp < 2; ++persp) {
        const std::int16_t* w = Net->ft_w + feature(Color(persp), p, sq) * H;
        for (int i = 0; i < H; ++i) a.v[persp][i] -= w[i];
    }
}

inline void copy(Accumulator& dst, const Accumulator& src) {
    const std::size_t bytes = std::size_t(Net->hidden) * sizeof(std::int16_t);
    std::memcpy(dst.v[0], src.v[0], bytes);
    std::memcpy(dst.v[1], src.v[1], bytes);
}

// Mudanças de um lance no tabuleiro. Depois de cancelados os pares que se anulam
// (na promoção o peão "entra" na casa final e logo "sai"), sobram no máximo 2 entradas
// e 2 saídas: roque (rei e torre); captura com promoção (peão e capturada saem, peça nova entra).
struct Dirty {
    int n_add = 0, n_sub = 0;
    int add_f[4][2], sub_f[4][2];  // [mudança][perspectiva] -> índice da entrada
    void add(Piece p, int sq) {
        const int fw = feature(WHITE, p, sq), fb = feature(BLACK, p, sq);
        for (int k = 0; k < n_sub; ++k)
            if (sub_f[k][WHITE] == fw) {  // saiu e voltou: nada muda
                --n_sub;
                sub_f[k][WHITE] = sub_f[n_sub][WHITE];
                sub_f[k][BLACK] = sub_f[n_sub][BLACK];
                return;
            }
        add_f[n_add][WHITE] = fw;
        add_f[n_add][BLACK] = fb;
        ++n_add;
    }
    void sub(Piece p, int sq) {
        const int fw = feature(WHITE, p, sq), fb = feature(BLACK, p, sq);
        for (int k = 0; k < n_add; ++k)
            if (add_f[k][WHITE] == fw) {  // entrou e saiu: nada muda
                --n_add;
                add_f[k][WHITE] = add_f[n_add][WHITE];
                add_f[k][BLACK] = add_f[n_add][BLACK];
                return;
            }
        sub_f[n_sub][WHITE] = fw;
        sub_f[n_sub][BLACK] = fb;
        ++n_sub;
    }
};

// dst = src + entradas novas - entradas removidas, numa passada só por perspectiva.
void update(Accumulator& dst, const Accumulator& src, const Dirty& d);

// Compara só a parte usada (para testes).
inline bool same(const Accumulator& a, const Accumulator& b) {
    const std::size_t bytes = std::size_t(Net->hidden) * sizeof(std::int16_t);
    return std::memcmp(a.v[0], b.v[0], bytes) == 0 && std::memcmp(a.v[1], b.v[1], bytes) == 0;
}

void refresh(Accumulator& a, const Piece board[64]);
int evaluate(const Accumulator& a, Color stm);         // AVX2 quando disponível
int evaluate_scalar(const Accumulator& a, Color stm);  // referência, sem instruções vetoriais

}  // namespace rizoma::nnue
