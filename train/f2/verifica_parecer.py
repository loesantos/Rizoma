"""Checks three numbers on the validation positions of data/f2.bin:
  1. paired comparison of the two 4500 TFLOP networks (positions where only one finds the move,
     and the 95% interval of the accuracy difference, with positions as units);
  2. how many target moves fall outside the geometric move mask used in evaluation;
  3. how many validation positions are in check.

Usage (from the repository root):
  python train/f2/verifica_parecer.py data/f2.bin

(Em português:)
Confere três números do parecer sobre o artigo, nas posições de validação de data/f2.bin.

  1. Comparação pareada das duas redes de 4500 TFLOP: em quantas posições só uma delas acerta
     o lance, e o intervalo de 95% da diferença de acerto (posições como unidades).
  2. Quantos lances-alvo ficam fora da máscara geométrica usada na avaliação.
  3. Quantas posições de validação estão em xeque.

Uso (na pasta Rizoma, com o .venv ativado):
  python train/f2/verifica_parecer.py data/f2.bin
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import MoveMask, PackedDataset, decode_boards  # noqa: E402
from sondas import build, to_board  # noqa: E402


def acertos(model, boards, policy, mask, device, batch=256):
    """Vetor booleano: a rede acerta o lance em cada posição com alvo."""
    out = []
    model.eval()
    with torch.no_grad():
        for lo in range(0, len(boards), batch):
            b = torch.from_numpy(boards[lo:lo + batch]).to(device)
            _, logits = model(b, T=None)
            logits = logits.masked_fill(~mask(b), float("-inf"))
            out.append(logits.argmax(1).cpu().numpy())
    pred = np.concatenate(out)
    return pred == policy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--runs", default="runs/f2")
    ap.add_argument("--a", default="escoamento_SASASA_mascara_4500", help="network A (file in runs/f2, without .pt)")
    ap.add_argument("--b", default="ref_transformer_viesdinamico_mascara_4500", help="network B")
    ap.add_argument("--val", type=int, default=20000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = PackedDataset(args.data)
    lo = len(data) - args.val
    boards, policy, _ = decode_boards(np.asarray(data.data[lo:]))
    has = policy >= 0
    boards, policy = boards[has], policy[has]
    n = len(policy)
    print(f"{n} posições de validação com lance-alvo")

    mask = MoveMask(device)
    with torch.no_grad():
        fora = 0
        for i in range(0, n, 1024):
            m = mask(torch.from_numpy(boards[i:i + 1024]).to(device)).cpu().numpy()
            fora += int((~m[np.arange(len(m)), policy[i:i + 1024]]).sum())
    print(f"lances-alvo fora da máscara de avaliação: {fora} de {n}")

    em_xeque = sum(to_board(b).is_check() for b in boards)
    print(f"posições em xeque: {em_xeque} de {n} ({100 * em_xeque / n:.1f}%)")

    acc = {}
    for nome in (args.a, args.b):
        state = torch.load(os.path.join(args.runs, nome + ".pt"), map_location="cpu", weights_only=False)
        model = build(state["args"])
        model.load_state_dict(state["model"])
        acc[nome] = acertos(model.to(device), boards, policy, mask, device)
        print(f"{nome}: {100 * acc[nome].mean():.2f}%")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    a, b = acc[args.a], acc[args.b]
    so_a, so_b = int((a & ~b).sum()), int((~a & b).sum())
    d = (so_a - so_b) / n
    se = math.sqrt((so_a + so_b) / n - d * d) / math.sqrt(n)
    print(f"só A acerta: {so_a}   só B acerta: {so_b}")
    print(f"diferença A - B: {100 * d:.2f} pontos  (IC95 {100 * (d - 1.96 * se):.2f} a {100 * (d + 1.96 * se):.2f})")


if __name__ == "__main__":
    main()
