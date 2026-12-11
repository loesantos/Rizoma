// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Formato binário das posições de treino: 32 bytes por posição.
// É o mesmo formato lido pelo treinador (train/dataset.py).

#pragma once

#include <cstdint>

#include "position.h"

namespace rizoma {

struct PackedPos {
    std::uint64_t occ;       // casas ocupadas
    std::uint8_t pieces[16]; // código da peça (0..11) de cada casa ocupada, em ordem crescente de casa;
                             // dois por byte, primeiro o nibble baixo
    std::int16_t score;      // avaliação em centipeões, do ponto de vista de quem joga
    std::uint8_t stm;        // 0 = brancas jogam, 1 = pretas
    std::uint8_t result;     // resultado da partida para quem joga: 0 derrota, 1 empate, 2 vitória, 255 desconhecido
    std::uint8_t depth;      // profundidade da avaliação
    std::uint8_t move[2];    // melhor lance (little-endian): origem | destino << 6 | promoção << 12,
                             // promoção 0 = nenhuma, 1 = cavalo, 2 = bispo, 3 = torre, 4 = dama;
                             // 0 = desconhecido. O roque é gravado como lance do rei (e1g1, e1c1...).
    std::uint8_t reserved;
};
static_assert(sizeof(PackedPos) == 32, "PackedPos deve ter 32 bytes");

inline std::uint16_t encode_move(Move m) {
    if (m == NO_MOVE) return 0;
    const int promo = move_type(m) == PROMOTION ? promo_type(m) - KNIGHT + 1 : 0;
    return std::uint16_t(from_sq(m) | (to_sq(m) << 6) | (promo << 12));
}

inline PackedPos pack(const Position& pos, int score, int result, int depth, Move best = NO_MOVE) {
    PackedPos p{};
    p.occ = pos.occupied;
    U64 b = pos.occupied;
    int i = 0;
    while (b && i < 32) {  // o formato comporta até 32 peças (o conversor descarta o resto)
        const int s = pop_lsb(b);
        const int code = pos.board[s];
        p.pieces[i / 2] |= std::uint8_t(i % 2 == 0 ? code : code << 4);
        ++i;
    }
    p.score = std::int16_t(score);
    p.stm = std::uint8_t(pos.stm);
    p.result = std::uint8_t(result);
    p.depth = std::uint8_t(depth > 255 ? 255 : depth);
    const std::uint16_t em = encode_move(best);
    p.move[0] = std::uint8_t(em & 0xFF);
    p.move[1] = std::uint8_t(em >> 8);
    return p;
}

// Comando: ./rizoma convert <saida.bin> [opções], lendo JSONL do Lichess pela entrada padrão.
int convert_lichess(int argc, char** argv);

// Par da fase F3: a raiz (com a avaliação profunda e o melhor lance) e uma posição k meios-lances
// adiante na variante principal, com a mesma avaliação vista por quem joga nela; k fica em
// folha.reserved. 64 bytes por par.
struct PackedPair {
    PackedPos root;
    PackedPos leaf;
};
static_assert(sizeof(PackedPair) == 64, "PackedPair deve ter 64 bytes");

// Comando: ./rizoma convertpv <saida.bin> [opções], lendo JSONL do Lichess pela entrada padrão.
int convert_pv_pairs(int argc, char** argv);

}  // namespace rizoma
