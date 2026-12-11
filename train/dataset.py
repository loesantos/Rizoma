"""Leitura das posições de treino no formato binário do Rizoma (32 bytes por posição).

O arquivo é gerado por `./rizoma convert` e já vem embaralhado. Cada lote é decodificado
em índices de entrada (até 32 peças por posição) para as duas perspectivas:
a de quem joga ("us") e a do adversário ("them"), exatamente como o motor faz.
"""
import numpy as np
import torch

RECORD = np.dtype([
    ("occ", "<u8"),
    ("pieces", "u1", 16),
    ("score", "<i2"),
    ("stm", "u1"),
    ("result", "u1"),
    ("depth", "u1"),
    ("move", "<u2"),  # melhor lance: origem | destino << 6 | promoção << 12 (0 = desconhecido)
    ("reserved", "u1"),
])
assert RECORD.itemsize == 32

INPUTS = 768
PAD = INPUTS  # índice "vazio" usado para completar as linhas
_SHIFTS = np.arange(64, dtype=np.uint64)
_SQUARES = np.arange(64, dtype=np.int64)


class PackedDataset:
    def __init__(self, path):
        self.data = np.memmap(path, dtype=RECORD, mode="r")

    def __len__(self):
        return len(self.data)

    def batches(self, batch_size, start, end, rng):
        """Lotes contíguos [start, end) em ordem de blocos sorteada (o arquivo já é embaralhado)."""
        n_blocks = (end - start) // batch_size
        for b in rng.permutation(n_blocks):
            lo = start + int(b) * batch_size
            yield np.asarray(self.data[lo:lo + batch_size])


def decode(records):
    """Registros -> (idx_us, idx_them, score, result, stm) como arrays numpy.

    idx_*: (N, 32) int64 com os índices das entradas ativas, completados com PAD.
    Registros inválidos são descartados, então N pode ser menor que len(records).
    """
    bits = ((records["occ"][:, None] >> _SHIFTS) & np.uint64(1)).astype(bool)  # (N, 64)
    # Descarta registros impossíveis: mais de 32 peças (posições montadas à mão no Lichess,
    # que versões antigas do conversor gravavam corrompidas) ou lado a jogar inválido.
    keep = (bits.sum(axis=1) <= 32) & (records["stm"] <= 1)
    if not keep.all():
        records, bits = records[keep], bits[keep]
    n = len(records)
    nib = np.empty((n, 32), dtype=np.int64)
    nib[:, 0::2] = records["pieces"] & 15
    nib[:, 1::2] = records["pieces"] >> 4
    rank = np.cumsum(bits, axis=1) - 1  # posição da casa entre as ocupadas
    rows, sqs = np.nonzero(bits)
    slots = rank[rows, sqs]
    codes = nib[rows, slots]
    color, ptype = codes // 6, codes % 6
    stm = records["stm"].astype(np.int64)

    out = []
    for persp in (stm, 1 - stm):
        p = persp[rows]
        rel = (color != p).astype(np.int64)
        s = np.where(p == 0, sqs, sqs ^ 56)
        idx = np.full((n, 32), PAD, dtype=np.int64)
        idx[rows, slots] = (rel * 6 + ptype) * 64 + s
        out.append(idx)
    return out[0], out[1], records["score"].astype(np.float32), records["result"], stm


def to_dense(idx, device):
    """(N, 32) índices -> (N, 768) entradas 0/1 no dispositivo (montado lá, para economizar transferência)."""
    idx = torch.from_numpy(idx).to(device, non_blocking=True)
    x = torch.zeros(idx.shape[0], INPUTS + 1, device=device)
    x.scatter_(1, idx, 1.0)
    return x[:, :INPUTS]


PIECE_CHARS = "PNBRQKpnbrqk"


def fen_to_indices(fen):
    """FEN -> (idx_us, idx_them) de uma posição, sem depender de bibliotecas de xadrez."""
    parts = fen.split()
    stm = 0 if len(parts) < 2 or parts[1] == "w" else 1
    pieces = []
    rank, file = 7, 0
    for ch in parts[0]:
        if ch == "/":
            rank, file = rank - 1, 0
        elif ch.isdigit():
            file += int(ch)
        else:
            pieces.append((PIECE_CHARS.index(ch), rank * 8 + file))
            file += 1
    result = []
    for persp in (stm, 1 - stm):
        idx = [PAD] * 32
        for i, (code, sq) in enumerate(pieces):
            rel = 0 if code // 6 == persp else 1
            s = sq if persp == 0 else sq ^ 56
            idx[i] = (rel * 6 + code % 6) * 64 + s
        result.append(np.array([idx], dtype=np.int64))
    return result[0], result[1]
