// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Geração de lances (pseudo-legais e legais) e perft.

#pragma once

#include "position.h"

namespace rizoma {

struct MoveList {
    Move moves[256];
    int size = 0;
    void add(Move m) { moves[size++] = m; }
    Move* begin() { return moves; }
    Move* end() { return moves + size; }
};

// GEN_ALL: todos os lances pseudo-legais.
// GEN_CAPTURES: capturas e promoções a dama (para a busca de quiescência).
enum GenType { GEN_ALL, GEN_CAPTURES };

void generate(const Position& pos, MoveList& list, GenType type);
void generate_legal(Position& pos, MoveList& list);

// Verdadeiro se o lance pseudo-legal não deixa o próprio rei em xeque.
bool is_legal(Position& pos, Move m);

U64 perft(Position& pos, int depth);

}  // namespace rizoma
