#!/usr/bin/env python3
"""Confere a máscara de lances da F2 contra os lances pseudo-legais do python-chess.

A máscara não conhece direito de roque nem en passant (o formato de treino não os guarda),
então as posições do teste são comparadas sem eles; os roques que a máscara admite
geometricamente não contam como erro.
Uso: python tests/test_mask.py   (requer torch e chess)
"""
import os
import random
import sys

import chess
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train", "f2"))
from data import MoveMask  # noqa: E402


def main():
    mm = MoveMask("cpu")
    rng = random.Random(4)
    boards, expected = [], []
    while len(boards) < 400:
        b = chess.Board()
        for _ in range(rng.randint(0, 90)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if b.is_game_over():
            continue
        rel = b if b.turn == chess.WHITE else b.mirror()  # referencial de quem joga
        rel.castling_rights = 0
        rel.ep_square = None
        codes = [12] * 64
        for sq, pc in rel.piece_map().items():
            codes[sq] = (0 if pc.color == chess.WHITE else 6) + pc.piece_type - 1
        boards.append(codes)
        expected.append({m.from_square * 64 + m.to_square for m in rel.pseudo_legal_moves})
    mask = mm(torch.tensor(boards))
    missing = extra = 0
    for i, exp in enumerate(expected):
        got = set(torch.nonzero(mask[i]).squeeze(1).tolist())
        missing += len(exp - got)
        extra += len({k for k in got - exp if not (k // 64 == 4 and k % 64 in (2, 6))})
    print(f"{len(boards)} posicoes; lances faltando na mascara: {missing}; lances a mais (fora roques): {extra}")
    sys.exit(1 if missing or extra else 0)


if __name__ == "__main__":
    main()
