#!/usr/bin/env python3
"""Gera uma base falsa no formato de lichess_db_eval.jsonl, para testar o caminho todo
(conversor -> treino -> motor) sem esperar a base real.

Uso: python3 tests/make_fake_lichess.py 200000 > data/fake.jsonl
     ./rizoma convert data/fake.bin < data/fake.jsonl
     python3 tests/make_fake_lichess.py 20000 12 > data/fake_pv.jsonl   # variantes de até 12 lances
     python3 tests/make_fake_lichess.py 20000 12 3 > data/fake_mpv.jsonl  # e até 3 variantes por posição

As "avaliações" são material (do ponto de vista das brancas) mais um pouco de ruído:
o suficiente para verificar que a rede aprende algo, não para jogar bem.
Requer: pip install chess
"""
import json
import random
import sys

import chess

VALUES = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 320, chess.ROOK: 500, chess.QUEEN: 900}


def material(board):
    return sum(v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK))) for p, v in VALUES.items())


def chess960_uci(board, move):
    """Lances de roque no formato do Lichess: rei 'captura' a própria torre."""
    if board.is_castling(move):
        rook_file = 7 if chess.square_file(move.to_square) == 6 else 0
        return chess.square_name(move.from_square) + chess.square_name(
            chess.square(rook_file, chess.square_rank(move.from_square)))
    return move.uci()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    pv_len = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    max_lines = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    rng = random.Random(7)
    written = 0
    while written < n:
        board = chess.Board()
        for _ in range(rng.randint(2, 90)):
            moves = list(board.legal_moves)
            if not moves or written >= n:
                break
            board.push(rng.choice(moves))
            if board.is_game_over() or rng.random() < 0.5:
                continue
            pvs = []
            for li in range(rng.randint(1, max_lines)):
                line, b2 = [], board.copy()
                for _ in range(rng.randint(1, pv_len)):
                    legal = list(b2.legal_moves)
                    if not legal:
                        break
                    mv = rng.choice(legal)
                    line.append(chess960_uci(b2, mv))
                    b2.push(mv)
                if not line:
                    break
                pv = {"line": " ".join(line)}
                if rng.random() < 0.03:
                    pv["mate"] = rng.choice([-3, 2, 5])
                else:
                    pv["cp"] = material(board) + rng.randint(-30, 30) - 40 * li
                pvs.append(pv)
            if not pvs:
                continue
            pv = pvs[0]
            depth = rng.randint(12, 45)
            evals = [{"pvs": pvs, "knodes": rng.randint(1000, 90000), "depth": depth}]
            if rng.random() < 0.3:  # avaliação extra, mais rasa e com outro valor: deve ser ignorada
                evals.append({"pvs": [{"cp": 9999, "line": pv["line"]}], "knodes": 10, "depth": depth - 5})
            fen = " ".join(board.fen().split()[:4])  # o Lichess omite os contadores de lances
            print(json.dumps({"fen": fen, "evals": evals}, separators=(",", ":")))
            written += 1


if __name__ == "__main__":
    main()
