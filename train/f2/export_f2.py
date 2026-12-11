"""Exporta o estrategista da F2 (checkpoint .pt) para o formato binário lido pelo motor.

Uso:
    python train/f2/export_f2.py runs/f2/escoamento_melhor_mascara_1500.pt rizoma.strat

Formato RZST v1 (little-endian):
    "RZST", u32 versão, u32 dim, heads, ray_ch, knight_ch, steps, mlp_mult, n_blocos,
    n_blocos bytes com o layout ("S"/"A"), depois os pesos em float32, na ordem de `tensors()`.
    As matrizes das camadas lineares vão transpostas (entrada x saída), que é a ordem que o
    laço em C++ percorre. O arquivo termina com "FIM!".
Só o estrategista sem conexões densas e sem núcleo recorrente é exportável (o que vai para o motor).
"""
import argparse
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import Rizoma  # noqa: E402

VERSION = 1


def build_model(ckpt):
    a = ckpt["args"]
    if a.get("dense") or a.get("recurrent"):
        raise SystemExit("só modelos sem conexões densas e sem núcleo recorrente podem ir para o motor")
    if (a.get("stream_variant", "completo") != "completo" or a.get("attn_bias", "estatico") != "estatico"
            or a.get("trunk", "padrao") != "padrao" or a.get("attack_maps")):
        raise SystemExit("este modelo é uma ablação ou referência de comparação; o motor não o implementa")
    if a.get("collision"):
        raise SystemExit("o motor ainda não implementa as extensões da colisão "
                         f"({', '.join(a['collision'])}); exporte só redes sem elas")
    model = Rizoma(dim=a["dim"], heads=a["heads"], blocks=a["blocks"], stream=a.get("stream", False),
                   layout=a.get("layout"))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def lin(layer):
    return [layer.weight.detach().t().contiguous(), layer.bias.detach()]


def ln(layer):
    return [layer.weight.detach(), layer.bias.detach()]


def tensors(model):
    out = [model.embed.weight.detach(), model.pos.detach()]
    for blk in model.blocks:
        if hasattr(blk, "inject"):  # escoamento
            out += ln(blk.ln) + lin(blk.inject) + lin(blk.gate) + lin(blk.knight)
            out += lin(blk.collide[0]) + lin(blk.collide[2])
        else:  # atenção
            out += ln(blk.ln1) + ln(blk.ln2) + lin(blk.qkv) + lin(blk.proj)
            out += lin(blk.mlp.net[0]) + lin(blk.mlp.net[2]) + [blk.pos_bias.detach()]
    out += ln(model.ln_out) + lin(model.value[0]) + lin(model.value[2]) + lin(model.pq) + lin(model.pk)
    return out


def layout_of(model):
    return "".join("S" if hasattr(b, "inject") else "A" for b in model.blocks)


def export(model, path):
    s0 = next((b for b in model.blocks if hasattr(b, "inject")), None)
    ray_ch = s0.ray_ch if s0 else 16
    knight_ch = s0.knight_ch if s0 else 16
    steps = s0.steps if s0 else 7
    a0 = next((b for b in model.blocks if not hasattr(b, "inject")), None)
    heads = a0.heads if a0 else 4
    dim = model.pos.shape[1]
    layout = layout_of(model)
    n_floats = 0
    with open(path, "wb") as f:
        f.write(b"RZST")
        f.write(struct.pack("<8I", VERSION, dim, heads, ray_ch, knight_ch, steps, 4, len(layout)))
        f.write(layout.encode("ascii"))
        for t in tensors(model):
            arr = t.float().cpu().numpy().astype("<f4", copy=False)
            f.write(np.ascontiguousarray(arr).tobytes())
            n_floats += arr.size
        f.write(b"FIM!")
    return layout, n_floats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("saida", nargs="?", default="rizoma.strat")
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ckpt)
    layout, n = export(model, args.saida)
    print(f"{args.saida}: layout {layout}, {n / 1e6:.2f} M parâmetros, "
          f"{os.path.getsize(args.saida) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
