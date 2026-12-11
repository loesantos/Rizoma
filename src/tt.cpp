// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "tt.h"

namespace rizoma {

TranspositionTable TT;

void TranspositionTable::resize(size_t megabytes) {
    if (megabytes < 1) megabytes = 1;
    const size_t clusters = megabytes * 1024 * 1024 / sizeof(TTCluster);
    size_t n = 1;
    while (n * 2 <= clusters) n *= 2;
    table_.assign(n, TTCluster());
    mask_ = n - 1;
}

void TranspositionTable::clear() {
    for (auto& c : table_) c = TTCluster();
    generation_ = 0;
}

TTEntry* TranspositionTable::probe(U64 key, bool& found) {
    TTCluster& c = table_[key & mask_];
    const std::uint32_t k = std::uint32_t(key >> 32);
    for (TTEntry& e : c.e)
        if (e.key32 == k && e.bound != BOUND_NONE) {
            found = true;
            return &e;
        }
    // Não achou: escolhe a entrada que vale menos (vazia, de busca antiga ou rasa).
    found = false;
    TTEntry* victim = &c.e[0];
    int worst = 1 << 30;
    for (TTEntry& e : c.e) {
        if (e.bound == BOUND_NONE) return &e;
        const int age = std::uint8_t(generation_ - e.generation);
        const int value = e.depth - 8 * age;
        if (value < worst) {
            worst = value;
            victim = &e;
        }
    }
    return victim;
}

void TranspositionTable::store(TTEntry* e, U64 key, Move move, int score, int eval, int depth, Bound bound) {
    const std::uint32_t k = std::uint32_t(key >> 32);
    // Na mesma posição, só substitui por busca nova, resultado exato ou profundidade parecida.
    if (e->key32 != k || e->generation != generation_ || bound == BOUND_EXACT || depth >= e->depth - 2) {
        if (move != NO_MOVE || e->key32 != k) e->move = move;
        e->key32 = k;
        e->score = std::int16_t(score);
        e->eval = std::int16_t(eval);
        e->depth = std::int16_t(depth);
        e->bound = bound;
        e->generation = generation_;
    }
}

int TranspositionTable::hashfull() const {
    int used = 0, total = 0;
    const size_t n = table_.size() < 250 ? table_.size() : 250;
    for (size_t i = 0; i < n; ++i)
        for (const TTEntry& e : table_[i].e) {
            ++total;
            used += e.bound != BOUND_NONE && e.generation == generation_;
        }
    return total ? used * 1000 / total : 0;
}

}  // namespace rizoma
