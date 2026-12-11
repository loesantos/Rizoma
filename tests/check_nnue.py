#!/usr/bin/env python3
"""Confere que o motor calcula a mesma avaliação que o modelo em PyTorch.

Uso: python tests/check_nnue.py ./rizoma runs/f1/ultimo.pt [arquivo_com_FENs]
Exporta o modelo, carrega no motor e compara as avaliações em várias posições.
A diferença vem do arredondamento dos pesos para inteiros: em média poucos centipeões,
no máximo algumas dezenas.
"""
import os
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from dataset import fen_to_indices, to_dense  # noqa: E402
from export import export, load_checkpoint  # noqa: E402
from model import SCALE  # noqa: E402

DEFAULT_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4k3/8/8/8/8/8/8/3QK3 w - - 0 1",
    "4k3/8/8/8/8/8/8/3QK3 b - - 0 1",
    "3qk3/8/8/8/8/8/8/4K3 w - - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 8",
]


def main():
    engine, ckpt = sys.argv[1], sys.argv[2]
    fens = DEFAULT_FENS
    if len(sys.argv) > 3:
        with open(sys.argv[3]) as f:
            fens = [line.strip() for line in f if line.strip()][:300]

    model = load_checkpoint(ckpt).eval()
    with tempfile.TemporaryDirectory() as tmp:
        net = os.path.join(tmp, "teste.nnue")
        export(model, net)
        script = f"setoption name EvalFile value {net}\n"
        script += "".join(f"position fen {fen}\neval\n" for fen in fens) + "quit\n"
        out = subprocess.run([engine], input=script, capture_output=True, text=True, timeout=120).stdout

    if "ERRO" in out:
        print(out)
        sys.exit(1)
    engine_evals = [int(line.split(":")[1].split("cp")[0]) for line in out.splitlines()
                    if line.startswith("Avaliacao NNUE")]
    worst, total = 0, 0.0
    with torch.no_grad():
        for fen, ev in zip(fens, engine_evals):
            us, them = fen_to_indices(fen)
            py = model(to_dense(us, "cpu"), to_dense(them, "cpu")).item() * SCALE
            worst = max(worst, abs(py - ev))
            total += abs(py - ev)
            if len(fens) <= 20:
                print(f"PyTorch {py:8.1f}  motor {ev:6d}   {fen}")
    mean = total / max(len(engine_evals), 1)
    print(f"\n{len(engine_evals)} posições; diferença média {mean:.1f} cp, maior {worst:.1f} cp")
    ok = len(engine_evals) == len(fens) and mean <= 5 and worst <= 40
    print("OK" if ok else "FALHOU")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
