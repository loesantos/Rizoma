"""Exporta um modelo treinado para o formato .nnue lido pelo motor (src/nnue.cpp).

Uso: python train/export.py runs/f1/ultimo.pt rizoma.nnue

Formato (little-endian):
  cabeçalho: "RZNN", versão=1, entradas, ocultos, QA, QB, SCALE (uint32)
  ft_w  int16 [entradas][ocultos]   = round(w * QA)        (QA = 510)
  ft_b  int16 [ocultos]             = round(b * QA)
  out_w int16 [2 * ocultos]         = round(w * QB)        (QB = 1024; primeiro quem joga, depois o adversário)
  out_b int32                       = round(b * QA * QB)
"""
import struct
import sys

import numpy as np
import torch

from model import NNUE, QA, QB, SCALE, INPUTS, FT_LIMIT, OUT_LIMIT


def export(model, path):
    # Garante as faixas que o motor supõe (checkpoints antigos tinham outros limites).
    with torch.no_grad():
        big = max(model.ft.weight.abs().max().item(), model.ft.bias.abs().max().item())
        if big > FT_LIMIT or model.out.weight.abs().max().item() > OUT_LIMIT:
            print(f"aviso: pesos acima dos limites ({big:.2f}); serão cortados na exportação")
        model.clip_weights()
    hidden = model.ft.out_features
    ft_w = model.ft.weight.detach().cpu().numpy().T  # (768, hidden)
    ft_b = model.ft.bias.detach().cpu().numpy()
    out_w = model.out.weight.detach().cpu().numpy().reshape(-1)  # (2*hidden,)
    out_b = float(model.out.bias.detach().cpu().numpy()[0])

    def q16(a, scale):
        q = np.round(a * scale)
        if np.abs(q).max() > 32767:
            raise ValueError("peso fora da faixa de int16; o treino deveria ter limitado os pesos")
        return q.astype("<i2")

    with open(path, "wb") as f:
        f.write(struct.pack("<4s6I", b"RZNN", 1, INPUTS, hidden, QA, QB, SCALE))
        f.write(q16(ft_w, QA).tobytes())
        f.write(q16(ft_b, QA).tobytes())
        f.write(q16(out_w, QB).tobytes())
        f.write(struct.pack("<i", int(round(out_b * QA * QB))))


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = NNUE(ckpt.get("hidden", 256))
    model.load_state_dict(ckpt["model"])
    return model


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    export(load_checkpoint(sys.argv[1]), sys.argv[2])
    print("rede exportada para", sys.argv[2])
