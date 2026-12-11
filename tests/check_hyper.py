"""Confere a correção do NNUE no motor (comando `hyper`) contra o PyTorch.

Uso:
    python tests/check_hyper.py data/f3_pares.bin runs/f3/correcao_posto8.pt [--hyper runs/f3/rizoma_posto8.hyper]

Para pares (raiz, posição adiante) do arquivo, calcula em PyTorch a avaliação corrigida da posição
adiante (contexto do estrategista na raiz, NNUE congelado, correção treinada) e compara com o que o
motor dá. A diferença vem só da quantização da camada de saída (pesos em 1/1024).
Aprovado se a diferença média ficar até 5 cp e a maior até 40 cp, como em check_nnue.py.
"""
import argparse
import os
import subprocess
import sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "train", "f3"))
from train_f3 import PAIR, FrozenNNUE, Correction, strategist_features, SCALE  # noqa: E402
from dataset import decode  # noqa: E402
from data import decode_boards  # noqa: E402
from export_f2 import build_model  # noqa: E402


def record_fen(r):
    occ = int(r["occ"])
    nib = []
    for b in r["pieces"]:
        nib += [int(b) & 15, int(b) >> 4]
    board = chess.Board(None)
    i = 0
    for sq in range(64):
        if occ >> sq & 1:
            c = nib[i]
            i += 1
            board.set_piece_at(sq, chess.Piece(c % 6 + 1, chess.WHITE if c < 6 else chess.BLACK))
    return f"{board.board_fen()} {'w' if r['stm'] == 0 else 'b'} - - 0 1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pares")
    ap.add_argument("correcao", help="correcao_posto<R>.pt de train_f3.py")
    ap.add_argument("--hyper", help="arquivo .hyper correspondente (padrão: ao lado do .pt)")
    ap.add_argument("--engine", default=os.path.join(ROOT, "rizoma"))
    ap.add_argument("--nnue", default=os.path.join(ROOT, "rizoma.nnue"))
    ap.add_argument("--strat", default=os.path.join(ROOT, "runs", "f2", "escoamento_melhor_mascara_1500.pt"))
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    ck = torch.load(args.correcao, map_location="cpu", weights_only=False)
    rank = ck["rank"]
    tag = "v" if ck.get("level_only") else str(rank)
    hyper = args.hyper or os.path.join(os.path.dirname(args.correcao), f"rizoma_posto{tag}.hyper")
    corr = Correction(ck["hidden2"], ck["ctx_dim"], rank, level_only=ck.get("level_only", False))
    corr.load_state_dict(ck["model"])
    corr.eval()
    nnue = FrozenNNUE(args.nnue, "cpu")
    strat = build_model(torch.load(args.strat, map_location="cpu", weights_only=False))

    pairs = np.asarray(np.memmap(args.pares, dtype=PAIR, mode="r")[: args.n])
    roots, leaves = pairs["root"], pairs["leaf"]
    with torch.no_grad():
        boards, _, _ = decode_boards(roots)
        ctx = strategist_features(strat, torch.from_numpy(boards))
        us, them, _, _, _ = decode(leaves)
        h = nnue.hidden_of(torch.from_numpy(us), torch.from_numpy(them))
        parity = torch.from_numpy((roots["stm"] != leaves["stm"]).astype(np.int64))
        ref = ((nnue.output(h) + corr(h, ctx, parity)) * SCALE).numpy()

    cmds = [f"setoption name HyperFile value {os.path.abspath(hyper)}"]
    for r, l in zip(roots, leaves):
        cmds += [f"position fen {record_fen(r)}", f"hyper {record_fen(l)}"]
    out = subprocess.run([args.engine], input="\n".join(cmds + ["quit"]) + "\n", capture_output=True,
                         text=True, timeout=300).stdout
    eng = [line.split() for line in out.splitlines() if line.startswith("nnue ")]
    if len(eng) != len(pairs):
        print(out)
        raise SystemExit(f"o motor respondeu {len(eng)} de {len(pairs)} posições")
    corrected = np.array([int(e[3]) for e in eng])
    scalar = np.array([int(e[5]) for e in eng])
    base = np.array([int(e[1]) for e in eng])
    diff = np.abs(corrected - ref)
    ok = diff.mean() <= 5 and diff.max() <= 40 and (corrected == scalar).all()
    print(f"posto {rank}, {len(pairs)} posições: diferença média {diff.mean():.1f} cp, maior {diff.max():.1f} cp; "
          f"AVX2 = escalar: {'sim' if (corrected == scalar).all() else 'NÃO'}; "
          f"a correção mudou a avaliação em {np.abs(corrected - base).mean():.0f} cp em média  "
          f"{'OK' if ok else 'FALHOU'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
