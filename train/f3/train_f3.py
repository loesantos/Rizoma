"""Phase F3, step 3: the strategist corrects the output layer of the NNUE (hypothesis H4).

At each move the strategist summarises the root into a context vector, and a small network turns
it into a low-rank correction of the NNUE output weights, used at every leaf of that search. The
NNUE and the strategist are frozen; only the correction is trained. Ranks compared: 0 (fixed
correction, the control), v (fixed correction plus a root-dependent level shift) and R (fixed
correction plus R directions weighted by the root context).

Usage:
  python train/f3/train_f3.py data/f3_mpv.bin --ranks 0,v,8

Outputs: runs/f3/rizoma_posto<R>.hyper (read by the engine) and runs/f3/resultados.csv.

(Em português:)
Fase F3, passo 3: o estrategista corrige a camada de saída do NNUE (hipótese H4).

A cada lance, o estrategista olha a raiz e produz um vetor de contexto (a média das casas na
sua última camada, a mesma entrada da cabeça de valor). Uma rede pequena transforma esse
contexto numa correção de posto baixo para os 2 x H pesos de saída do NNUE, usada em todas as
folhas da busca daquele lance. O NNUE e o estrategista ficam congelados; só a correção treina.

Dados: pares (raiz, posição k meios-lances adiante na variante principal), de `./rizoma convertpv`.
A posição adiante recebe a avaliação profunda da raiz; o NNUE sozinho a avalia estaticamente.

Modos comparados (o controle é o que dá sentido ao resultado):
    posto 0: correção fixa, sem olhar a raiz (só "mais treino em posições de variante principal")
    posto v: correção fixa + um deslocamento de nível que depende da raiz (sem mudar os pesos);
             mede quanto do ganho vem só de o estrategista "saber" quanto vale a raiz
    posto R: correção fixa + R direções ponderadas pelo contexto da raiz

Como há folhas com o mesmo lado a jogar da raiz (k par) e com o lado contrário (k ímpar),
cada paridade tem sua própria correção.

Uso:
    python train/f3/train_f3.py data/f3_mpv.bin --ranks 0,v,8

Além do erro, a validação mede o que importa para a busca: se, entre posições da mesma raiz com
avaliações profundas diferentes (dados com várias variantes, --min-lines 2), a avaliação corrigida
acerta a ordem mais vezes que o NNUE, e se a correção achata as diferenças (dispersão < 1).
Saídas: runs/f3/rizoma_posto<R>.hyper (formato RZHY lido pelo motor), runs/f3/resultados.csv.
"""
import argparse
import csv
import datetime
import math
import os
import struct
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "f2"))
from dataset import RECORD, decode, PAD  # noqa: E402
from data import decode_boards  # noqa: E402
from export_f2 import build_model  # noqa: E402

PAIR = np.dtype([("root", RECORD), ("leaf", RECORD)])
QA, QB, SCALE = 510, 1024, 400
OUT_LIMIT = 4.0
HYPER_VERSION = 1


# ------------------------------------------------------------------------------------------
# NNUE congelado, lido do próprio arquivo do motor (a correção é treinada sobre a rede que joga)
# ------------------------------------------------------------------------------------------

class FrozenNNUE:
    def __init__(self, path, device):
        with open(path, "rb") as f:
            magic, version, inputs, hidden, qa, qb, scale = struct.unpack("<4s6I", f.read(28))
            if magic != b"RZNN" or (qa, qb, scale) != (QA, QB, SCALE):
                raise SystemExit(f"{path}: rede em formato inesperado")
            ft_w = np.frombuffer(f.read(inputs * hidden * 2), dtype="<i2").reshape(inputs, hidden)
            ft_b = np.frombuffer(f.read(hidden * 2), dtype="<i2")
            out_w = np.frombuffer(f.read(2 * hidden * 2), dtype="<i2")
            out_b = struct.unpack("<i", f.read(4))[0]
        self.hidden = hidden
        self.out_w_int = out_w.copy()
        # tabela da primeira camada com uma linha de zeros no fim para o índice PAD
        table = np.zeros((inputs + 1, hidden), dtype=np.float32)
        table[:inputs] = ft_w / QA
        self.table = torch.from_numpy(table).to(device)
        self.ft_b = torch.from_numpy(ft_b.astype(np.float32) / QA).to(device)
        self.out_w = torch.from_numpy(out_w.astype(np.float32) / QB).to(device)
        self.out_b = out_b / (QA * QB)

    def checksum(self):
        return int(self.out_w_int.astype(np.uint16).astype(np.uint64).sum()) & 0xFFFFFFFF

    def hidden_of(self, idx_us, idx_them):
        """Ativações ocultas (N, 2H), exatamente como o motor: CReLU do acumulador."""
        a = nn.functional.embedding_bag(idx_us, self.table, mode="sum") + self.ft_b
        b = nn.functional.embedding_bag(idx_them, self.table, mode="sum") + self.ft_b
        return torch.cat([a.clamp(0, 1), b.clamp(0, 1)], dim=1)

    def output(self, h):
        return h @ self.out_w + self.out_b


# ------------------------------------------------------------------------------------------
# Correção
# ------------------------------------------------------------------------------------------

class Correction(nn.Module):
    """Saída corrigida = (w + dw[p] + sum_r z_r(c) U[p, r]) . h + b + db[p] + z_b(c), p = paridade."""

    def __init__(self, h2, ctx_dim, rank, mlp=64, level_only=False):
        super().__init__()
        self.rank = rank
        self.dw = nn.Parameter(torch.zeros(2, h2))
        self.db = nn.Parameter(torch.zeros(2))
        if rank:
            self.net = nn.Sequential(nn.Linear(ctx_dim, mlp), nn.GELU(), nn.Linear(mlp, 2 * (rank + 1)))
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)
            self.U = nn.Parameter(torch.randn(2, rank, h2) * (1.0 / math.sqrt(h2)))
            if level_only:  # U = 0 fixo: o contexto só desloca o nível (formato igual ao do posto 1)
                self.U = nn.Parameter(torch.zeros(2, rank, h2), requires_grad=False)

    def forward(self, h, ctx, parity):
        rows = torch.arange(h.shape[0], device=h.device)
        out = (h * self.dw[parity]).sum(1) + self.db[parity]
        if self.rank:
            z = self.net(ctx).view(-1, 2, self.rank + 1)[rows, parity]       # (N, R+1)
            proj = torch.einsum("nh,prh->npr", h, self.U)[rows, parity]        # (N, R)
            out = out + (z[:, :-1] * proj).sum(1) + z[:, -1]
        return out


# ------------------------------------------------------------------------------------------
# Contexto do estrategista (calculado uma vez por raiz e guardado ao lado dos pares)
# ------------------------------------------------------------------------------------------

@torch.no_grad()
def strategist_features(model, boards):
    x = model.embed(boards) + model.pos
    states = [x]
    for i, blk in enumerate(model.blocks):
        model.run_block(blk, i, states)
    return model.ln_out(states[-1]).mean(dim=1)


def root_ids(pairs):
    """Índice da raiz de cada par (raízes repetidas recebem o mesmo índice)."""
    raw = np.ascontiguousarray(pairs["root"]).view(np.dtype((np.void, RECORD.itemsize)))
    uniq, first, inverse = np.unique(raw, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def contexts(pairs, strat_ckpt, cache, device):
    first, inverse = root_ids(pairs)
    if os.path.exists(cache):
        ctx = np.load(cache)
        if len(ctx) == len(first):
            print(f"contexto lido de {cache}")
            return ctx, inverse
    ckpt = torch.load(strat_ckpt, map_location="cpu", weights_only=False)
    model = build_model(ckpt).to(device)
    roots = np.asarray(pairs["root"][first])
    out = np.zeros((len(first), model.pos.shape[1]), dtype=np.float16)
    t0 = time.time()
    bs = 256
    for lo in range(0, len(roots), bs):
        boards, _, _ = decode_boards(roots[lo:lo + bs])
        f = strategist_features(model, torch.from_numpy(boards).to(device))
        out[lo:lo + bs] = f.float().cpu().numpy().astype(np.float16)
        if (lo // bs) % 200 == 0:
            print(f"\r  contexto: {lo + bs}/{len(roots)} raízes ({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    np.save(cache, out)
    return out, inverse


# ------------------------------------------------------------------------------------------
# Treino
# ------------------------------------------------------------------------------------------

def batch_tensors(pairs, idx, ctx_all, inverse, device):
    recs = np.asarray(pairs[idx])
    leaf = recs["leaf"]
    idx_us, idx_them, score, _, stm = decode(leaf)
    if len(score) != len(idx):
        raise SystemExit("par com posição inválida no arquivo (gere de novo com ./rizoma convertpv)")
    parity = (recs["root"]["stm"] != leaf["stm"]).astype(np.int64)
    ctx = ctx_all[inverse[idx]].astype(np.float32)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    return t(idx_us), t(idx_them), t(score), t(parity), t(ctx)


def run_epoch(nnue, corr, pairs, order, ctx_all, inverse, bs, device, opt=None, sched=None, collect=False):
    total = base_total = 0.0
    n = 0
    kept = {"idx": [], "target": [], "base": [], "corr": []}
    for lo in range(0, len(order), bs):
        idx = np.sort(order[lo:lo + bs])
        us, them, score, parity, ctx = batch_tensors(pairs, idx, ctx_all, inverse, device)
        with torch.no_grad():
            h = nnue.hidden_of(us, them)
            base = nnue.output(h)
            target = torch.sigmoid(score / SCALE)
        out = base + corr(h, ctx, parity)
        loss = torch.mean((torch.sigmoid(out) - target) ** 2)
        if opt:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        total += loss.item() * len(idx)
        base_total += torch.mean((torch.sigmoid(base) - target) ** 2).item() * len(idx)
        n += len(idx)
        if collect:
            kept["idx"].append(idx)
            kept["target"].append(target.cpu().numpy())
            kept["base"].append(torch.sigmoid(base).detach().cpu().numpy())
            kept["corr"].append(torch.sigmoid(out).detach().cpu().numpy())
    if collect:
        return total / max(n, 1), base_total / max(n, 1), {k: np.concatenate(v) for k, v in kept.items()}
    return total / max(n, 1), base_total / max(n, 1)


def contrast_metrics(kept, pairs, inverse, min_gap=0.05):
    """O que importa para a busca: dentro de uma mesma raiz (e mesma paridade), a avaliação
    ordena as posições como a busca profunda? Devolve (acerto de ordem do NNUE, acerto corrigido,
    número de comparações, dispersão), com dispersão = variação da avaliação corrigida em torno
    da média de cada grupo dividida pela do NNUE (abaixo de 1: a correção achata as diferenças)."""
    idx = kept["idx"]
    recs = np.asarray(pairs[idx])
    parity = (recs["root"]["stm"] != recs["leaf"]["stm"]).astype(np.int64)
    group = inverse[idx] * 2 + parity
    order = np.argsort(group, kind="stable")
    g, t, b, c = group[order], kept["target"][order], kept["base"][order], kept["corr"][order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    ok_b = ok_c = total = 0
    var_b = var_c = 0.0
    for lo, hi in zip(starts, ends):
        if hi - lo < 2:
            continue
        tt, bb, cc = t[lo:hi], b[lo:hi], c[lo:hi]
        var_b += float(((bb - bb.mean()) ** 2).sum())
        var_c += float(((cc - cc.mean()) ** 2).sum())
        dt = tt[:, None] - tt[None, :]
        mask = np.triu(np.abs(dt) >= min_gap, 1)
        if not mask.any():
            continue
        s = np.sign(dt[mask])
        ok_b += int((np.sign((bb[:, None] - bb[None, :])[mask]) == s).sum())
        ok_c += int((np.sign((cc[:, None] - cc[None, :])[mask]) == s).sum())
        total += int(mask.sum())
    if total == 0:
        return float("nan"), float("nan"), 0, var_c / max(var_b, 1e-12)
    return ok_b / total, ok_c / total, total, var_c / max(var_b, 1e-12)


def export_hyper(corr, nnue, ctx_dim, path):
    with open(path, "wb") as f:
        f.write(b"RZHY")
        mlp = corr.net[0].out_features if corr.rank else 0
        f.write(struct.pack("<6I", HYPER_VERSION, 2 * nnue.hidden, corr.rank, ctx_dim, mlp, nnue.checksum()))
        w = lambda t: f.write(t.detach().float().cpu().numpy().astype("<f4").tobytes())
        w(corr.dw)
        w(corr.db)
        if corr.rank:
            w(corr.net[0].weight.t().contiguous())
            w(corr.net[0].bias)
            w(corr.net[2].weight.t().contiguous())
            w(corr.net[2].bias)
            w(corr.U)
        f.write(b"FIM!")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pares", help="file produced by ./rizoma convertpv")
    ap.add_argument("--nnue", default=os.path.join(ROOT, "rizoma.nnue"))
    ap.add_argument("--strat", default=os.path.join(ROOT, "runs", "f2", "escoamento_melhor_mascara_1500.pt"))
    ap.add_argument("--ranks", default="0,8", help="ranks to train, comma-separated (0 = control)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "f3"))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    pairs = np.memmap(args.pares, dtype=PAIR, mode="r")
    nnue = FrozenNNUE(args.nnue, device)
    ctx_all, inverse = contexts(pairs, args.strat, args.pares + ".ctx.npy", device)
    ctx_dim = ctx_all.shape[1]

    # validação: 5% das raízes (todas as posições delas ficam fora do treino)
    is_val = (inverse % 20) == 0
    train_idx, val_idx = np.nonzero(~is_val)[0], np.nonzero(is_val)[0]
    print(f"{len(pairs)} pares de {len(ctx_all)} raízes; treino {len(train_idx)}, validação {len(val_idx)}; "
          f"NNUE {nnue.hidden} ocultos; dispositivo {device}")

    for token in args.ranks.split(","):
        level_only = token.strip() == "v"
        rank = 1 if level_only else int(token)
        tag = "v" if level_only else str(rank)
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        corr = Correction(2 * nnue.hidden, ctx_dim, rank, level_only=level_only).to(device)
        n_params = sum(p.numel() for p in corr.parameters() if p.requires_grad)
        steps = args.epochs * (len(train_idx) // args.batch)
        opt = torch.optim.AdamW([p for p in corr.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / max(steps, 1))))
        t0 = time.time()
        print(f"\nposto {tag}: {n_params} parâmetros")
        for ep in range(args.epochs):
            corr.train()
            tr, tr_base = run_epoch(nnue, corr, pairs, rng.permutation(train_idx), ctx_all, inverse,
                                    args.batch, device, opt, sched)
            corr.eval()
            with torch.no_grad():
                va, va_base, kept = run_epoch(nnue, corr, pairs, val_idx, ctx_all, inverse, args.batch, device,
                                              collect=True)
            acc_b, acc_c, n_cmp, spread = contrast_metrics(kept, pairs, inverse)
            print(f"  época {ep + 1}: treino {tr:.6f}  validação {va:.6f}  (NNUE sem correção {va_base:.6f}, "
                  f"{100 * (1 - va / va_base):+.2f}%)  {time.time() - t0:.0f} s", flush=True)
            if n_cmp:
                print(f"           ordem entre posições da mesma raiz: NNUE {100 * acc_b:.2f}%, corrigida "
                      f"{100 * acc_c:.2f}% ({n_cmp} comparações); dispersão {spread:.2f}", flush=True)
            else:
                print(f"           dispersão {spread:.2f} (sem pares com valores diferentes na mesma raiz: "
                      f"gere os dados com --min-lines 2 para medir a ordem)", flush=True)
        path = os.path.join(args.out, f"rizoma_posto{tag}.hyper")
        export_hyper(corr, nnue, ctx_dim, path)
        torch.save({"model": corr.state_dict(), "rank": rank, "level_only": level_only, "ctx_dim": ctx_dim,
                    "hidden2": 2 * nnue.hidden, "args": vars(args)},
                   os.path.join(args.out, f"correcao_posto{tag}.pt"))
        csv_path = os.path.join(args.out, "resultados.csv")
        if os.path.exists(csv_path):  # arquivo de uma versão anterior, com outras colunas: guarda à parte
            with open(csv_path) as f:
                if "ordem_nnue_pct" not in f.readline():
                    os.replace(csv_path, os.path.join(args.out, "resultados_v1.csv"))
        new = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["data", "arquivo", "pares", "posto", "parametros", "epocas", "erro_val_nnue",
                            "erro_val_corrigido", "ganho_pct", "ordem_nnue_pct", "ordem_corrigida_pct", "comparacoes",
                            "dispersao", "minutos", "semente"])
            w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), os.path.basename(args.pares),
                        len(pairs), tag, n_params, args.epochs, f"{va_base:.6f}", f"{va:.6f}",
                        f"{100 * (1 - va / va_base):.2f}", f"{100 * acc_b:.2f}", f"{100 * acc_c:.2f}", n_cmp,
                        f"{spread:.3f}", f"{(time.time() - t0) / 60:.1f}", args.seed])
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
