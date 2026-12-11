"""Confere a inferência do estrategista em C++ contra o PyTorch.

Uso:
    python tests/check_strategist.py runs/f2/escoamento_melhor_mascara_1500.pt [--engine ./rizoma] [--strat rizoma.strat]

Para cada posição de teste, roda o modelo do checkpoint em PyTorch (CPU, float32) e o comando
`strat` do motor, e compara o valor e a nota (logit) de cada lance legal.
Aprovado se a maior diferença ficar abaixo de 1e-3 (as contas são as mesmas, em float32).
"""
import argparse
import os
import subprocess
import sys

import chess
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train", "f2"))
from export_f2 import build_model  # noqa: E402

FENS = [
    chess.STARTING_FEN,
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "rnbqkbnr/pp1ppppp/8/2pP4/8/8/PPP1PPPP/RNBQKBNR w KQkq c6 0 3",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "6k1/5pp1/7p/8/8/7P/5PP1/3R2K1 w - - 0 1",
    "2r3k1/p4p2/3Rp2p/1p2P1pK/8/1P4P1/P3Q2P/1q6 b - - 0 1",
]


def board_codes(board):
    """64 fichas no referencial de quem joga (igual a train/f2/data.py)."""
    stm = board.turn  # True = brancas
    codes = [12] * 64
    for sq, piece in board.piece_map().items():
        t = piece.piece_type - 1  # P N B R Q K -> 0..5
        own = piece.color == stm
        rel = sq if stm else sq ^ 56
        codes[rel] = t if own else 6 + t
    return codes


def policy_index(move, white):
    f, t = move.from_square, move.to_square
    if not white:
        f, t = f ^ 56, t ^ 56
    return f * 64 + t


def uci_name(board, move):
    """Nome do lance como o motor escreve (roque como rei para g1/c1)."""
    return move.uci()


def engine_output(engine, strat, fen):
    cmds = f"setoption name StrategistFile value {strat}\nposition fen {fen}\nstrat\nquit\n"
    out = subprocess.run([engine], input=cmds, capture_output=True, text=True, timeout=60).stdout
    value, logits = None, {}
    for line in out.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "valor":
            value = float(parts[1])
        elif len(parts) == 3 and len(parts[0]) in (4, 5):
            logits[parts[0]] = float(parts[1])
    return value, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--engine", default=os.path.join(HERE, "..", "rizoma"))
    ap.add_argument("--strat", default=os.path.join(HERE, "..", "rizoma.strat"))
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ckpt)
    strat = os.path.abspath(args.strat)

    worst_v, worst_p, n_moves = 0.0, 0.0, 0
    for fen in FENS:
        board = chess.Board(fen)
        with torch.no_grad():
            v, pol = model(torch.tensor([board_codes(board)]))
        v_ref, pol = v.item(), pol[0]
        v_eng, logits = engine_output(args.engine, strat, fen)
        if v_eng is None:
            raise SystemExit("o motor não respondeu ao comando strat (estrategista carregado?)")
        worst_v = max(worst_v, abs(v_ref - v_eng))
        legal = list(board.legal_moves)
        if len(logits) != len(legal):
            raise SystemExit(f"{fen}: motor deu {len(logits)} lances, python-chess {len(legal)}")
        for mv in legal:
            ref = pol[policy_index(mv, board.turn)].item()
            worst_p = max(worst_p, abs(ref - logits[uci_name(board, mv)]))
            n_moves += 1
        top = max(legal, key=lambda m: pol[policy_index(m, board.turn)].item())
        print(f"{fen[:60]:60s} valor {v_ref:+.4f} / {v_eng:+.4f}  melhor {top.uci()}")
    ok = worst_v < 1e-3 and worst_p < 1e-3
    print(f"\n{len(FENS)} posições, {n_moves} lances; maior diferença: valor {worst_v:.2e}, "
          f"política {worst_p:.2e}  {'OK' if ok else 'FALHOU'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
