"""Linear probes: what each block of the trained networks represents about the board geometry.

For each model and each layer (the input and the output of every block), a logistic-regression
probe on the frozen per-square features predicts five properties computed exactly with
python-chess: square attacked by the opponent (ataque_adv), square attacked by the side to move
(ataque_meu), own piece attacked and undefended (pendurada), own piece pinned to its king
(cravada), and own piece that is the only blocker between an own slider and the enemy king, a
potential discovered check (descoberta). The score is the area under the ROC curve on held-out
validation positions. The same probes on the untrained architectures serve as controls.

Usage (from the repository root; a few minutes per model on the GPU):
  python train/f2/sondas.py data/f2.bin
  python train/f2/sondas.py data/f2.bin --modelos escoamento transformer --posicoes 6000

Output: runs/f2/sondas.csv (one row per model, layer and property) and a summary on screen.

(Em português:)
Sondas lineares: o que cada bloco das redes treinadas representa sobre a geometria do tabuleiro.

Para cada modelo e cada camada (a entrada e a saída de cada bloco), treina-se um classificador
linear (regressão logística) sobre o vetor de cada casa, com os pesos congelados, para prever
cinco propriedades calculadas exatamente com o python-chess:

  ataque_adv   a casa é atacada por alguma peça do adversário        (todas as casas)
  ataque_meu   a casa é atacada por alguma peça minha                (todas as casas)
  pendurada    minha peça é atacada e não está defendida             (casas com peça minha, sem o rei)
  cravada      minha peça está cravada contra o meu rei              (idem)
  descoberta   minha peça é a única entre uma peça minha de longo    (idem)
               alcance e o rei adversário: movê-la dá xeque descoberto

As duas primeiras exigem seguir os raios até a primeira peça; as três últimas exigem relacionar
duas ou três peças ao longo de um raio. A medida é a área sob a curva ROC (AUC) nas posições de
teste: 0,5 é o acaso, 1 é a separação perfeita. Como controle, as mesmas sondas são treinadas nas
mesmas arquiteturas sem treino (pesos aleatórios): o que a sonda acha ali vem da arquitetura,
não do aprendizado.

As posições são as de validação (o final de data/f2.bin, que nenhum modelo viu no treino),
divididas por posição entre treino e teste das sondas.

Uso (na pasta Rizoma, com o .venv ativado; uns poucos minutos na GPU):
  python train/f2/sondas.py data/f2.bin
  python train/f2/sondas.py data/f2.bin --modelos escoamento transformer --posicoes 6000

Saída: runs/f2/sondas.csv (uma linha por modelo, camada e propriedade) e um resumo na tela.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

try:
    import chess
except ImportError:
    sys.exit("falta o python-chess: pip install chess")

from data import PackedDataset, decode_boards
from models import Rizoma

# (rótulo, arquivo em runs/f2 sem .pt, tem controle sem treino)
MODELOS = [
    ("escoamento", "escoamento_SASASA_mascara", True),
    ("hibrido", "hibrido_SASASA_viesdinamico_mascara", True),
    ("transformer", "transformer_mascara", True),
    ("transformer_viesdinamico", "ref_transformer_viesdinamico_mascara", True),
    ("transformer_ataques", "ref_transformer_ataques_mascara", True),
    ("resnet", "ref_resnet_mascara", True),
    ("sem_porta", "ablacao_sem_porta_SASASA_mascara", True),
    ("ortogonal", "ablacao_ortogonal_SASASA_mascara", True),
    ("sem_cavalo", "ablacao_sem_cavalo_SASASA_mascara", True),
    ("escoamento_1500", "escoamento_melhor_mascara_1500", False),
    ("transformer_viesdinamico_1500", "ref_transformer_viesdinamico_mascara_1500", False),
    ("resnet_1500", "ref_resnet_mascara_1500", False),
]
TODAS_CASAS = ("ataque_adv", "ataque_meu")
MINHAS_PECAS = ("pendurada", "cravada", "descoberta")
CONCEITOS = TODAS_CASAS + MINHAS_PECAS
PIECE = {0: chess.PAWN, 1: chess.KNIGHT, 2: chess.BISHOP, 3: chess.ROOK, 4: chess.QUEEN, 5: chess.KING}


# ------------------------------------------------------------------------- rótulos exatos

def to_board(codes):
    """Tabuleiro do referencial da rede: minhas peças são as brancas e sobem o tabuleiro."""
    board = chess.Board(None)
    for sq, c in enumerate(codes):
        if c < 12:
            board.set_piece_at(sq, chess.Piece(PIECE[int(c) % 6], chess.WHITE if c < 6 else chess.BLACK))
    board.turn = chess.WHITE
    return board


def discovering_pieces(board):
    """Minhas peças que, ao sair, abrem um raio de uma peça minha de longo alcance até o rei adversário."""
    king = board.king(chess.BLACK)
    found = set()
    if king is None:
        return found
    for sq in board.pieces(chess.BISHOP, chess.WHITE) | board.pieces(chess.ROOK, chess.WHITE) | \
            board.pieces(chess.QUEEN, chess.WHITE):
        if not chess.ray(sq, king):
            continue
        straight = chess.square_file(sq) == chess.square_file(king) or chess.square_rank(sq) == chess.square_rank(king)
        kind = board.piece_type_at(sq)
        if (straight and kind == chess.BISHOP) or (not straight and kind == chess.ROOK):
            continue
        between = chess.SquareSet(chess.between(sq, king)) & board.occupied
        if len(between) == 1:
            b = next(iter(between))
            if board.color_at(b) == chess.WHITE:
                found.add(b)
    return found


def labels(boards):
    """boards (N,64) -> dicionário conceito -> (N,64) int8, com -1 onde a casa não entra na sonda."""
    n = len(boards)
    out = {c: np.full((n, 64), -1, dtype=np.int8) for c in CONCEITOS}
    for i, codes in enumerate(boards):
        board = to_board(codes)
        disc = discovering_pieces(board)
        for sq in range(64):
            adv = bool(board.attackers(chess.BLACK, sq))
            meu = bool(board.attackers(chess.WHITE, sq))
            out["ataque_adv"][i, sq] = adv
            out["ataque_meu"][i, sq] = meu
            c = codes[sq]
            if c < 5:  # minha peça, sem o rei
                out["pendurada"][i, sq] = adv and not meu
                out["cravada"][i, sq] = board.is_pinned(chess.WHITE, sq)
                out["descoberta"][i, sq] = sq in disc
    return out


# ------------------------------------------------------------------------- modelos e camadas

def build(args):
    g = args.get
    return Rizoma(g("dim", 128), g("heads", 4), g("blocks", 6), g("stream", False), g("dense", False),
                  g("recurrent", False), g("core_blocks", 2), layout=g("layout"), collision=g("collision") or (),
                  stream_variant=g("stream_variant", "completo"), attn_bias=g("attn_bias", "estatico"),
                  trunk=g("trunk", "padrao"), res_blocks=g("res_blocks", 4), attack_maps=g("attack_maps", False))


def block_kinds(model):
    if model.trunk in ("resnet", "resnet_xadrez", "mobilenet_xadrez"):
        return ["C"] * len(model.blocks)
    if model.layout:
        return list(model.layout)
    return ["S" if model.stream and i % 2 == 0 else "A" for i in range(len(model.blocks))]


@torch.no_grad()
def gather_all(model, boards_t, indices, device, batch=256):
    """Uma passada pela rede. Devolve feats[camada][chave] = vetores (M,dim) em float16 das casas
    pedidas em indices[chave] = (posição, casa); camada 0 é a entrada, camada k a saída do bloco k
    (como no forward do modelo)."""
    from models import attack_counts
    n_layers = 1 + len(model.blocks)
    parts = [{key: [] for key in indices} for _ in range(n_layers)]
    for lo in range(0, len(boards_t), batch):
        hi = min(lo + batch, len(boards_t))
        boards = boards_t[lo:hi].to(device)
        sel = {}
        for key, (pos, sq) in indices.items():
            m = (pos >= lo) & (pos < hi)
            sel[key] = (torch.from_numpy(pos[m] - lo).to(device), torch.from_numpy(sq[m]).to(device))
        x = model.embed(boards) + model.pos
        if model.attack_in is not None:
            x = x + model.attack_in(attack_counts(boards))
        for layer in range(n_layers):
            if layer:
                x = model.blocks[layer - 1](x)
            for key, (p, s) in sel.items():
                parts[layer][key].append(x[p, s].half().cpu())
    return [{key: torch.cat(v) for key, v in layer.items()} for layer in parts]


# ------------------------------------------------------------------------- sonda e medida

def auc(scores, y):
    """Área sob a curva ROC pela estatística de Mann-Whitney (com empates resolvidos pela média)."""
    y = y.bool()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(scores)
    ranks = torch.empty(len(scores), dtype=torch.float64)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    s_sorted = scores[order]
    # empates: média dos postos
    _, inv, counts = torch.unique_consecutive(s_sorted, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        start = torch.cumsum(counts, 0) - counts
        mean_rank = (start + (counts + 1) / 2.0).double()
        ranks[order] = mean_rank[inv]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def probe(x_tr, y_tr, x_te, y_te, device, steps=300):
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-5
    xt = ((x_tr - mu) / sd).to(device)
    yt = y_tr.float().to(device)
    w = torch.zeros(xt.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    pos_w = torch.tensor((len(yt) - yt.sum().item()) / max(yt.sum().item(), 1.0), device=device)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(xt @ w + b, yt, pos_weight=pos_w) + 1e-4 * (w * w).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        scores = (((x_te - mu) / sd).to(device) @ w + b).cpu()
    return auc(scores, y_te)


def sample_index(valid_mask, positions, per_position, rng):
    """Pares (posição, casa) para as sondas: casas válidas, até per_position por posição."""
    pos_list, sq_list = [], []
    for p in positions:
        valid = np.nonzero(valid_mask[p])[0]
        if per_position and len(valid) > per_position:
            valid = rng.choice(valid, per_position, replace=False)
        pos_list.append(np.full(len(valid), p))
        sq_list.append(valid)
    return np.concatenate(pos_list), np.concatenate(sq_list)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--runs", default="runs/f2")
    ap.add_argument("--modelos", nargs="*", default=None, help="labels from MODELOS (default: all that exist)")
    ap.add_argument("--posicoes", type=int, default=20000, help="validation positions used (probe training + test)")
    ap.add_argument("--teste", type=float, default=1 / 3, help="fraction of the positions for testing the probes")
    ap.add_argument("--casas", type=int, default=8, help="squares sampled per position for the all-squares probes")
    ap.add_argument("--val", type=int, default=20000, help="size of the validation set at the end of the file")
    ap.add_argument("--sem-controle", action="store_true", help="skip the probes on untrained networks")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    data = PackedDataset(args.data)
    lo = len(data) - args.val
    boards, _, _ = decode_boards(np.asarray(data.data[lo:lo + min(args.posicoes, args.val)]))
    n = len(boards)
    t0 = time.time()
    lab = labels(boards)
    print(f"{n} posições de validação; rótulos calculados em {time.time() - t0:.0f} s")

    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    n_te = int(n * args.teste)
    te_pos, tr_pos = np.sort(perm[:n_te]), np.sort(perm[n_te:])
    # Dois grupos de casas: todas (ataques) e as minhas peças sem o rei (as outras três).
    # Cada grupo usa os mesmos pares (posição, casa) para todas as suas propriedades.
    groups = {}
    for group, concepts, k in (("todas", TODAS_CASAS, args.casas), ("pecas", MINHAS_PECAS, 0)):
        valid = lab[concepts[0]] >= 0
        idx = {"treino": sample_index(valid, tr_pos, k, rng), "teste": sample_index(valid, te_pos, 2 * k, rng)}
        ys = {c: {part: torch.from_numpy(lab[c][idx[part]].astype(np.int64)) for part in idx} for c in concepts}
        groups[group] = (idx, ys)
        for c in concepts:
            print(f"  {c:11}: treino {len(ys[c]['treino']):7} casas ({100 * ys[c]['treino'].float().mean():5.1f}% "
                  f"positivas), teste {len(ys[c]['teste']):7} ({int(ys[c]['teste'].sum())} positivas)")
    boards_t = torch.from_numpy(boards)

    chosen = [m for m in MODELOS if args.modelos is None or m[0] in args.modelos]
    out_path = os.path.join(args.runs, "sondas.csv")
    fields = ["modelo", "checkpoint", "treinada", "camada", "bloco", "conceito", "auc", "positivas_teste", "casas_teste"]
    rows = []
    for label, ckpt_name, control in chosen:
        path = os.path.join(args.runs, ckpt_name + ".pt")
        if not os.path.exists(path):
            print(f"(pulando {label}: não encontrei {path})")
            continue
        state = torch.load(path, map_location="cpu", weights_only=False)
        variants = [("sim", state["model"])]
        if control and not args.sem_controle:
            variants.append(("nao", None))
        for trained, weights in variants:
            torch.manual_seed(0)
            model = build(state["args"])
            if weights is not None:
                model.load_state_dict(weights)
            model.to(device).eval()
            kinds = ["entrada"] + block_kinds(model)
            t0 = time.time()
            indices = {(g, part): idx[part] for g, (idx, _) in groups.items() for part in idx}
            feats = gather_all(model, boards_t, indices, device)
            for layer, kind in enumerate(kinds):
                for g, (idx, ys) in groups.items():
                    x = {part: feats[layer][(g, part)].float() for part in idx}
                    for c, y in ys.items():
                        a = probe(x["treino"], y["treino"], x["teste"], y["teste"], device)
                        rows.append({"modelo": label, "checkpoint": ckpt_name, "treinada": trained,
                                     "camada": layer, "bloco": kind, "conceito": c, "auc": f"{a:.4f}",
                                     "positivas_teste": int(y["teste"].sum()), "casas_teste": len(y["teste"])})
            best = {c: max(float(r["auc"]) for r in rows if r["modelo"] == label and r["treinada"] == trained
                           and r["conceito"] == c) for c in CONCEITOS}
            print(f"{label:30} {'treinada' if trained == 'sim' else 'sem treino':10} melhor AUC: " +
                  "  ".join(f"{c} {best[c]:.3f}" for c in CONCEITOS) + f"  ({time.time() - t0:.0f} s)", flush=True)
            del model, feats
            if device.type == "cuda":
                torch.cuda.empty_cache()
        with open(out_path, "w", newline="") as f:  # regrava a cada modelo: um corte não perde tudo
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)

    # Resumo: AUC na entrada (só peça e casa), na saída da última camada e, sem treino, na última camada.
    print("\nAUC por propriedade: entrada -> última camada  [mesma arquitetura sem treino, última camada]")
    print(f"{'modelo':30}" + "".join(f"{c:>24}" for c in CONCEITOS))

    def pick(label, trained, c, layer):
        sub = [r for r in rows if r["modelo"] == label and r["treinada"] == trained and r["conceito"] == c]
        if not sub:
            return None
        r = min(sub, key=lambda r: r["camada"]) if layer == "primeira" else max(sub, key=lambda r: r["camada"])
        return float(r["auc"])

    for label in dict.fromkeys(r["modelo"] for r in rows):
        line = f"{label:30}"
        for c in CONCEITOS:
            cell = f"{pick(label, 'sim', c, 'primeira'):.3f} -> {pick(label, 'sim', c, 'ultima'):.3f}"
            ctrl = pick(label, "nao", c, "ultima")
            cell += f" [{ctrl:.3f}]" if ctrl is not None else "        "
            line += f"{cell:>24}"
        print(line)
    print(f"\nresultados em {out_path}")


if __name__ == "__main__":
    main()
