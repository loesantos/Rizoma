"""Tático NNUE do Rizoma (fase F1): 768 -> H (x2 perspectivas) -> 1, com H múltiplo de 32 (256, 512, 768...).

A saída está em unidades de SCALE centipeões: avaliação_cp = saída * SCALE.
As faixas de pesos são limitadas para caberem nos inteiros do motor (ver export.py).
"""
import torch
from torch import nn

INPUTS = 768
HIDDEN = 256
QA = 510
QB = 1024
SCALE = 400

# Limites que garantem que nada transborda na versão inteira do motor (src/nnue.h):
# acumulador int16 com até 32 peças + viés: 33 * 1.9 * 510 < 32767
FT_LIMIT = 1.9
# saída: pesos * 1024 cabem em int16, e a soma de até 2 x 512 termos 510 * 4096 cabe em int32
OUT_LIMIT = 4.0


class NNUE(nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.ft = nn.Linear(INPUTS, hidden)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x_us, x_them):
        a = torch.clamp(self.ft(x_us), 0.0, 1.0)
        b = torch.clamp(self.ft(x_them), 0.0, 1.0)
        return self.out(torch.cat([a, b], dim=1)).squeeze(1)

    @torch.no_grad()
    def clip_weights(self):
        self.ft.weight.clamp_(-FT_LIMIT, FT_LIMIT)
        self.ft.bias.clamp_(-FT_LIMIT, FT_LIMIT)
        self.out.weight.clamp_(-OUT_LIMIT, OUT_LIMIT)
