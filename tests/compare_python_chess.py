#!/usr/bin/env python3
"""Compara o gerador de lances do Rizoma com o python-chess em posições aleatórias.

Uso: python3 tests/compare_python_chess.py ./rizoma [n_posicoes] [profundidade]
Requer: pip install chess
Gera partidas aleatórias, sorteia posições e compara o perft dividido lance a lance.
"""
import random
import subprocess
import sys

import chess


def perft(board, depth):
    if depth == 0:
        return 1
    total = 0
    for move in board.legal_moves:
        board.push(move)
        total += perft(board, depth - 1)
        board.pop()
    return total


def random_positions(n, seed=2026):
    rng = random.Random(seed)
    positions = []
    while len(positions) < n:
        board = chess.Board()
        for _ in range(rng.randint(4, 120)):
            moves = list(board.legal_moves)
            if not moves:
                break
            # Prefere capturas e promoções às vezes, para chegar a finais e casos raros.
            special = [m for m in moves if board.is_capture(m) or m.promotion]
            board.push(rng.choice(special if special and rng.random() < 0.4 else moves))
        if not board.is_game_over():
            positions.append(board.fen())
    return positions


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "./rizoma"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    fens = random_positions(n)
    script = "".join(f"position fen {f}\ngo perft {depth}\n" for f in fens) + "quit\n"
    out = subprocess.run([engine], input=script, capture_output=True, text=True, timeout=1800).stdout

    blocks, current = [], {}
    for line in out.splitlines():
        if line.startswith("Nodes searched:"):
            blocks.append(current)
            current = {}
        elif ": " in line and not line.startswith("info"):
            move, count = line.split(": ")
            current[move] = int(count)

    errors = 0
    for fen, got in zip(fens, blocks):
        board = chess.Board(fen)
        ref = {}
        for move in board.legal_moves:
            board.push(move)
            ref[move.uci()] = perft(board, depth - 1)
            board.pop()
        if ref != got:
            errors += 1
            print("DIVERGENCIA:", fen)
            for m in sorted(set(ref) | set(got)):
                if ref.get(m) != got.get(m):
                    print(f"   {m}: python-chess {ref.get(m)}  rizoma {got.get(m)}")
    print(f"{len(fens) - errors}/{len(fens)} posicoes identicas (perft {depth})")
    sys.exit(1 if errors or len(blocks) != len(fens) else 0)


if __name__ == "__main__":
    main()
