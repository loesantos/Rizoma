// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Tabela de transposição.

#pragma once

#include <vector>

#include "types.h"

namespace rizoma {

enum Bound : std::uint8_t { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

constexpr int EVAL_NONE = -32768;  // avaliação estática não guardada (posição em xeque)

// 16 bytes; quatro entradas formam um grupo de 64 bytes (uma linha de cache). O índice do grupo
// vem dos bits baixos da chave; a entrada guarda os 32 bits altos para conferir.
struct TTEntry {
    std::uint32_t key32 = 0;
    Move move = NO_MOVE;
    std::int16_t score = 0;
    std::int16_t eval = EVAL_NONE;
    std::int16_t depth = -1;
    std::uint8_t bound = BOUND_NONE;
    std::uint8_t generation = 0;
};
static_assert(sizeof(TTEntry) == 16, "TTEntry deve ter 16 bytes");

constexpr int TT_BUCKET = 4;
struct alignas(64) TTCluster {
    TTEntry e[TT_BUCKET];
};

class TranspositionTable {
public:
    void resize(size_t megabytes);
    void clear();
    void new_search() { ++generation_; }
    // Devolve a entrada da posição (found = true) ou a que deve ser substituída por ela.
    TTEntry* probe(U64 key, bool& found);
    void store(TTEntry* e, U64 key, Move move, int score, int eval, int depth, Bound bound);
    std::uint8_t generation() const { return generation_; }
    int hashfull() const;

private:
    std::vector<TTCluster> table_;
    size_t mask_ = 0;
    std::uint8_t generation_ = 0;
};

extern TranspositionTable TT;

// Mates são guardados relativos ao nó, não à raiz.
inline int score_to_tt(int s, int ply) {
    return s >= VALUE_MATE_IN_MAX ? s + ply : s <= -VALUE_MATE_IN_MAX ? s - ply : s;
}
inline int score_from_tt(int s, int ply) {
    return s >= VALUE_MATE_IN_MAX ? s - ply : s <= -VALUE_MATE_IN_MAX ? s + ply : s;
}

}  // namespace rizoma
