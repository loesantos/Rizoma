#!/usr/bin/env python3
"""Confere a propagação geométrica (Pilar 1) contra os ataques reais das peças.

Com transmissão 1 nas casas vazias e 0 nas ocupadas, e injeção 1 nas casas com torre,
bispo ou dama (nas direções em que cada uma anda), a população que chega a cada casa
tem de ser positiva exatamente nas casas atacadas por essas peças.
Uso: python tests/test_stream.py   (requer torch e chess)
"""
import os
import random
import sys

import chess
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train", "f2"))
from models import RAY_DIRS, StreamBlock  # noqa: E402

ORTHO = [i for i, (df, dr) in enumerate(RAY_DIRS) if df == 0 or dr == 0]
DIAG = [i for i in range(8) if i not in ORTHO]


def main():
    block = StreamBlock(dim=8)
    rng = random.Random(5)
    checked = errors = 0
    for _ in range(300):
        board = chess.Board()
        for _ in range(rng.randint(0, 80)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        inject = torch.zeros(1, 64, 8, 1)
        gate = torch.ones(1, 64, 8, 1)
        expected = set()
        for sq, piece in board.piece_map().items():
            gate[0, sq] = 0.0
            if piece.piece_type in (chess.ROOK, chess.QUEEN):
                inject[0, sq, ORTHO] = 1.0
            if piece.piece_type in (chess.BISHOP, chess.QUEEN):
                inject[0, sq, DIAG] = 1.0
            if piece.piece_type in (chess.ROOK, chess.BISHOP, chess.QUEEN):
                expected |= set(board.attacks(sq))
        arrived = block.propagate(inject, gate)[0].sum(dim=(1, 2))
        got = {sq for sq in range(64) if arrived[sq] > 0}
        checked += 1
        errors += got != expected
    print(f"{checked} posicoes; {errors} com diferenca entre a propagacao e os ataques reais")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
