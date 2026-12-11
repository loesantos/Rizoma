// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Posição: tabuleiro, FEN, chave Zobrist, fazer e desfazer lances.

#pragma once

#include <string>
#include <vector>

#include "bitboard.h"
#include "nnue.h"

namespace rizoma {

struct StateInfo {
    U64 key;
    int castling;
    int ep;
    int halfmove;
    Piece captured;
};

class Position {
public:
    Piece board[64];
    U64 pieces_bb[12];
    U64 color_bb[2];
    U64 occupied;
    Color stm;
    int castling;
    int ep;        // casa de en passant, só quando a captura é possível; senão NO_SQ
    int halfmove;  // regra dos 50 lances
    int fullmove;
    U64 key;

    static const char* StartFEN;

    Position() { set_fen(StartFEN); }

    bool set_fen(const std::string& fen);
    std::string fen() const;
    std::string pretty() const;

    U64 pieces(Color c, PieceType t) const { return pieces_bb[make_piece(c, t)]; }
    U64 pieces(PieceType t) const { return pieces_bb[t] | pieces_bb[t + 6]; }
    int king_sq(Color c) const { return lsb(pieces(c, KING)); }

    bool attacked(int sq, Color by) const;
    U64 attackers_to(int sq, U64 occ) const;
    bool in_check() const { return attacked(king_sq(stm), ~stm); }
    bool is_capture(Move m) const { return board[to_sq(m)] != NO_PIECE || move_type(m) == EN_PASSANT; }
    // Troca estática (SEE): a sequência de capturas na casa de destino, cada lado sempre com a
    // peça de menor valor, rende pelo menos `threshold` para quem faz o lance? (Ignora cravadas.)
    bool see_ge(Move m, int threshold) const;
    bool has_non_pawn_material(Color c) const {
        return (pieces(c, KNIGHT) | pieces(c, BISHOP) | pieces(c, ROOK) | pieces(c, QUEEN)) != 0;
    }

    void make(Move m);
    void unmake(Move m);
    void make_null();
    void unmake_null();

    // Repetição desde o último lance irreversível (basta uma, dentro da busca).
    bool is_repetition() const;
    bool insufficient_material() const;
    int game_ply() const { return int(states.size()); }

    // Acumulador do NNUE da posição atual (só é mantido quando há rede carregada).
    // É calculado sob demanda: os lances só anotam o que mudou, e o cálculo acontece aqui,
    // a partir do último acumulador pronto. Lances que nunca são avaliados não custam nada.
    const nnue::Accumulator& accumulator() const;
    // Recalcula o acumulador do zero e reinicia a pilha (chamado no início da busca).
    void refresh_accumulator();

private:
    std::vector<StateInfo> states;
    std::vector<U64> keys;
    struct AccEntry {
        nnue::Accumulator acc;
        nnue::Dirty dirty;  // mudanças em relação à entrada anterior
        bool computed;
    };
    mutable std::vector<AccEntry> accs;  // um por lance feito; desfazer = descartar o último
    nnue::Dirty dirty;                   // mudanças do lance em andamento

    void clear();
    void put_piece(Piece p, int s, bool upd = false);
    void remove_piece(int s, bool upd = false);
    void move_piece(int from, int to, bool upd = false);
    U64 compute_key() const;
};

void init_zobrist();

}  // namespace rizoma
