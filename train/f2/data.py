"""Dados da F2: posições como 64 "fichas" (uma por casa), vistas por quem joga.

O tabuleiro é espelhado na vertical quando as pretas jogam, e as cores são trocadas,
de modo que a rede sempre vê "as minhas peças subindo o tabuleiro".
Códigos das casas: 0..5 = minhas peças (P N B R Q K), 6..11 = do adversário, 12 = vazia.
Alvos: valor (probabilidade de vitória, a partir de cp) e política (índice origem*64+destino
do melhor lance, no mesmo referencial espelhado; promoções são tratadas como o lance de peão).
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dataset import PackedDataset, RECORD  # noqa: E402,F401

EMPTY = 12
_SHIFTS = np.arange(64, dtype=np.uint64)
_SQ = np.arange(64)


def decode_boards(records):
    """Registros -> (tabuleiros (N,64) int64, política (N,) int64 ou -1, cp (N,) float32)."""
    bits = ((records["occ"][:, None] >> _SHIFTS) & np.uint64(1)).astype(bool)
    keep = (bits.sum(axis=1) <= 32) & (records["stm"] <= 1)
    if not keep.all():
        records, bits = records[keep], bits[keep]
    n = len(records)
    nib = np.empty((n, 32), dtype=np.int64)
    nib[:, 0::2] = records["pieces"] & 15
    nib[:, 1::2] = records["pieces"] >> 4
    rank = np.cumsum(bits, axis=1) - 1
    rows, sqs = np.nonzero(bits)
    codes = nib[rows, rank[rows, sqs]]
    stm = records["stm"].astype(np.int64)

    black = stm[rows] == 1
    rel_sq = np.where(black, sqs ^ 56, sqs)
    color = codes // 6
    rel_code = np.where(color == stm[rows], codes % 6, 6 + codes % 6)
    boards = np.full((n, 64), EMPTY, dtype=np.int64)
    boards[rows, rel_sq] = rel_code

    mv = records["move"].astype(np.int64)
    frm, to = mv & 63, (mv >> 6) & 63
    flip = stm == 1
    frm = np.where(flip, frm ^ 56, frm)
    to = np.where(flip, to ^ 56, to)
    policy = np.where(mv == 0, -1, frm * 64 + to)
    return boards, policy, records["score"].astype(np.float32)


def to_tensors(boards, policy, score, device):
    return (torch.from_numpy(boards).to(device, non_blocking=True),
            torch.from_numpy(policy).to(device, non_blocking=True),
            torch.from_numpy(score).to(device, non_blocking=True))


# ---------------------------------------------------------------------------------------
# Máscara de lances possíveis (pseudo-legais) para a política.
#
# Para cada par (origem, destino) a tabela diz que tipo de peça pode fazer aquele
# movimento no tabuleiro vazio; por posição, verifica-se que a origem tem peça minha,
# o destino não tem peça minha, as casas intermediárias estão livres e, para peões,
# que o avanço vai para casa vazia e a captura para casa inimiga.
# Não considera cravadas, xeque, direito de roque nem en passant: é um filtro grosso,
# que tira da escolha as ~4000 combinações impossíveis. Se o lance do alvo cair fora da
# máscara (en passant, por exemplo), ele é incluído mesmo assim.
# ---------------------------------------------------------------------------------------

class MoveMask:
    def __init__(self, device):
        geom = torch.zeros(7, 4096, dtype=torch.bool)  # 6 tipos + "sem peça minha"
        push = torch.zeros(4096, dtype=torch.bool)
        cap = torch.zeros(4096, dtype=torch.bool)
        between = torch.zeros(4096, 64)
        for f in range(64):
            ff, fr = f % 8, f // 8
            for t in range(64):
                if t == f:
                    continue
                k = f * 64 + t
                tf, tr = t % 8, t // 8
                df, dr = tf - ff, tr - fr
                straight = df == 0 or dr == 0
                diagonal = abs(df) == abs(dr)
                if straight or diagonal:  # casas estritamente entre f e t
                    sf, sr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
                    x, y = ff + sf, fr + sr
                    while (x, y) != (tf, tr):
                        between[k, y * 8 + x] = 1
                        x, y = x + sf, y + sr
                geom[3, k] = straight          # torre
                geom[2, k] = diagonal          # bispo
                geom[4, k] = straight or diagonal  # dama
                geom[1, k] = (abs(df), abs(dr)) in ((1, 2), (2, 1))  # cavalo
                geom[5, k] = max(abs(df), abs(dr)) == 1 or (f == 4 and t in (2, 6))  # rei (e roque)
                if df == 0 and (dr == 1 or (dr == 2 and fr == 1)):
                    push[k] = True  # avanço de peão (minhas peças sempre sobem)
                if abs(df) == 1 and dr == 1:
                    cap[k] = True   # captura de peão
        geom[0] = push | cap
        self.geom = geom.to(device)
        self.push, self.cap = push.to(device), cap.to(device)
        self.between_t = between.t().contiguous().to(device)  # (64, 4096)
        self.frm = torch.arange(4096, device=device) // 64
        self.to = torch.arange(4096, device=device) % 64

    def __call__(self, boards, policy=None):
        own = boards < 6
        enemy = (boards >= 6) & (boards < 12)
        occ = (own | enemy).float()
        ptype = torch.where(own, boards, torch.full_like(boards, 6))  # 6 = sem peça minha
        pf = ptype[:, self.frm]                       # (B, 4096) tipo da peça na origem
        ok = self.geom[pf, torch.arange(4096, device=boards.device)]
        ok &= ~own[:, self.to]
        ok &= (occ @ self.between_t) == 0            # caminho livre
        to_occ, to_enemy = occ[:, self.to] > 0, enemy[:, self.to]
        pawn_ok = (self.push & ~to_occ) | (self.cap & to_enemy)
        ok &= torch.where(pf == 0, pawn_ok, torch.ones_like(ok))
        if policy is not None:  # o lance do alvo sempre entra
            has = policy >= 0
            rows = torch.nonzero(has).squeeze(1)
            ok[rows, policy[has]] = True
        return ok
