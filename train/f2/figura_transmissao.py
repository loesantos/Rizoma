"""Figure of the transmission tau learned by the streaming blocks (Fig. 3 of the paper).

Usage (from the repository root):
  python train/f2/figura_transmissao.py runs/f2/escoamento_melhor_mascara_1500.pt games.pgn transmission.pdf

Takes one position every 4 plies from ply 10 of each game in the PGN, seen by the side to move,
and computes tau = sigmoid(gate(LayerNorm(x))) at the input of each streaming block, per square
and direction. Panels a-c: mean tau over the 4 orthogonal and the 4 diagonal directions, by
square content (mean and 10-90 percentiles); d-e: the same means in block 2 for one position.

(Em português:)
Figura da transmissão τ aprendida pelos blocos de escoamento (Figura 2 do artigo).

Uso (na pasta Rizoma, com o .venv ativado):
  python train/f2/figura_transmissao.py runs/f2/escoamento_melhor_mascara_1500.pt \
      ../Conexo/experiments/disputa_rizoma_20261207_1711/partidas.pgn paper/figures/transmission.pdf

Lê as partidas do PGN, pega uma posição a cada 4 meios-lances a partir do 10º, vista por quem joga,
e calcula τ = sigmoid(gate(LayerNorm(x))) na entrada de cada bloco de escoamento, por casa e direção.
(a-c) média de τ nas 4 direções ortogonais e nas 4 diagonais, por conteúdo da casa (média e
percentis 10-90); (d-e) as mesmas médias no bloco 2 numa posição de exemplo.
"""
import argparse
import os
import sys

import chess
import chess.pgn
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import Rizoma, StreamBlock  # noqa: E402

EXAMPLE_FEN = "2rq2k1/1pr2pp1/p3bn1p/2np4/3N4/4P1N1/PP1QBPPP/R4RK1 b - - 3 19"
GLYPH = {chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B", chess.ROOK: "R", chess.QUEEN: "Q", chess.KING: "K"}


def build(a):
    g = a.get
    return Rizoma(g("dim", 128), g("heads", 4), g("blocks", 6), g("stream", False), g("dense", False),
                  g("recurrent", False), g("core_blocks", 2), layout=g("layout"), collision=g("collision") or (),
                  stream_variant=g("stream_variant", "completo"), attn_bias=g("attn_bias", "estatico"),
                  trunk=g("trunk", "padrao"), res_blocks=g("res_blocks", 4), attack_maps=g("attack_maps", False))


def relative(board):
    """Tabuleiro visto por quem joga: espelhado quando as pretas jogam."""
    return board if board.turn == chess.WHITE else board.mirror()


def codes_of(board):
    c = np.full(64, 12, dtype=np.int64)
    for sq, p in relative(board).piece_map().items():
        c[sq] = (p.piece_type - 1) + (0 if p.color == chess.WHITE else 6)
    return c


@torch.no_grad()
def gates(model, codes):
    x = model.embed(torch.from_numpy(codes)) + model.pos
    out = []
    for blk in model.blocks:
        if isinstance(blk, StreamBlock):
            out.append(torch.sigmoid(blk.gate(blk.ln(x))))
        x = blk(x)
    return torch.stack(out, 1).numpy()  # (N, blocos S, 64, 8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("pgn")
    ap.add_argument("out")
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build(state["args"])
    model.load_state_dict(state["model"])
    model.eval()

    boards = []
    with open(args.pgn) as f:
        while (game := chess.pgn.read_game(f)) is not None:
            b = game.board()
            for i, mv in enumerate(game.mainline_moves()):
                b.push(mv)
                if i >= 10 and i % 4 == 0:
                    boards.append(codes_of(b))
    boards = np.array(boards)
    tau = np.concatenate([gates(model, boards[i:i + 512]) for i in range(0, len(boards), 512)])
    orth, diag = tau[..., :4].mean(-1), tau[..., 4:].mean(-1)  # as 4 primeiras direções são ortogonais
    print(f"{len(boards)} posições")

    ex_board = chess.Board(EXAMPLE_FEN)
    ex_t = gates(model, codes_of(ex_board)[None])[0]
    ex_orth, ex_diag = ex_t[..., :4].mean(-1), ex_t[..., 4:].mean(-1)
    rb = relative(ex_board)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "legend.frameon": False})
    order = [12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    xlab = ["empty", "P", "N", "B", "R", "Q", "K", "P", "N", "B", "R", "Q", "K"]
    xpos = np.array([-0.9, 1.4, 2.4, 3.4, 4.4, 5.4, 6.4, 7.8, 8.8, 9.8, 10.8, 11.8, 12.8])
    c_orth, c_diag = "#1f5fa8", "#d9822b"
    titles = ["Block 1: lines open", "Block 2: diagonals too", "Block 3: by position"]

    fig = plt.figure(figsize=(6.3, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.55, wspace=0.17)
    top = [fig.add_subplot(gs[0, j]) for j in range(3)]
    for j, ax in enumerate(top):
        for vals, col, mk, off, lab in ((orth, c_orth, "o", -0.14, "along ranks and files"),
                                        (diag, c_diag, "D", 0.14, "along diagonals")):
            for k, code in enumerate(order):
                v = vals[:, j][boards == code]
                lo, hi = np.percentile(v, [10, 90])
                ax.plot([xpos[k] + off] * 2, [lo, hi], color=col, lw=0.9, alpha=0.6, solid_capstyle="butt")
                ax.plot(xpos[k] + off, v.mean(), mk, color=col, ms=3.6, label=lab if k == 0 else None)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(-2.2, 13.4)
        ax.set_xticks(xpos)
        ax.set_xticklabels(xlab)
        ax.set_title(titles[j])
        if j:
            ax.set_yticklabels([])
        for xc, word in ((3.9, "own"), (10.3, "opponent")):
            ax.text(xc, -0.21, word, ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7, color="0.35")
    top[0].set_ylabel("transmission τ")
    handles, labels = top[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.975), ncol=2, handletextpad=0.3,
               columnspacing=1.5)
    top[2].text(0.97, 0.97, "↑ higher = ray passes", transform=top[2].transAxes, ha="right", va="top", fontsize=7,
                color="0.45")

    bot = gs[1, :].subgridspec(1, 3, width_ratios=[1, 1, 0.06], wspace=0.12)
    boards_ax = [fig.add_subplot(bot[0, j]) for j in range(2)]
    cax = fig.add_subplot(bot[0, 2])
    for ax, vals, name in zip(boards_ax, (ex_orth[1], ex_diag[1]), ("along ranks and files", "along diagonals")):
        im = ax.imshow(vals.reshape(8, 8), origin="lower", cmap="viridis", vmin=0, vmax=1,
                       extent=(-0.5, 7.5, -0.5, 7.5))
        for sq, p in rb.piece_map().items():
            s = GLYPH[p.piece_type] if p.color else GLYPH[p.piece_type].lower()
            ax.text(chess.square_file(sq), chess.square_rank(sq), s, ha="center", va="center", fontsize=8,
                    fontweight="bold", color="white" if p.color else "black",
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="black" if p.color else "white")])
        ax.set_xticks(range(8))
        ax.set_xticklabels("abcdefgh")
        ax.set_yticks(range(8))
        ax.set_yticklabels(range(1, 9))
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"Block 2, {name}")
    boards_ax[1].set_yticklabels([])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("transmission τ")
    cb.set_ticks([0, 0.5, 1])
    cb.outline.set_visible(False)
    for ax, letter in zip(top + boards_ax, "abcde"):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(args.out)
    print("figura em", args.out)


if __name__ == "__main__":
    main()
