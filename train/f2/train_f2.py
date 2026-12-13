"""Strategist experiments (phase F2): streaming and other ideas against a reference transformer,
at an equal training budget in floating-point operations.

Each run trains one model with a fixed compute budget (--budget, in training TFLOP), appends its
metrics to runs/f2/resultados.csv and saves runs/f2/<name>.pt. An interrupted run resumes from
the last saved progress when the same command is run again.

Examples (from the repository root, with the Python environment activated):
  python train/f2/train_f2.py data/f2.bin --budget 300                       # reference transformer
  python train/f2/train_f2.py data/f2.bin --budget 300 --stream              # streaming
  python train/f2/train_f2.py data/f2.bin --budget 300 --mask --layout SASASA --seed 2
  python train/f2/train_f2.py data/f2.bin --budget 300 --mask --attn-bias dinamico
  python train/f2/train_f2.py data/f2.bin --budget 300 --mask --trunk resnet

data/f2.bin comes from:
  zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convert data/f2.bin --keep-tactical --max 30000000

See REPRODUCING.md for the runs behind each table of the paper.

(Em português:)
Experimentos da F2: o estrategista Rizoma contra o transformer de referência, com custo igual.

Cada execução treina um modelo com um orçamento fixo de computação (--budget, em TFLOP de
treino) e grava as métricas em runs/f2/resultados.csv. Com o mesmo orçamento, as
comparações respondem às hipóteses do projeto:
  H1  --stream     propagação geométrica substitui parte da atenção com menos custo?
  H2  --dense      conexões rizomáticas superam a conexão residual comum?
  H3  --recurrent  o núcleo recorrente fica melhor ao iterar mais do que no treino?

Exemplos (na pasta Rizoma, com o .venv ativado):
  python train/f2/train_f2.py data/f2.bin --budget 300
  python train/f2/train_f2.py data/f2.bin --budget 300 --stream
  python train/f2/train_f2.py data/f2.bin --budget 300 --dense
  python train/f2/train_f2.py data/f2.bin --budget 300 --recurrent --eval-T 2 4 8 16
  python train/f2/train_f2.py data/f2.bin --budget 300 --stream --dense --recurrent --eval-T 2 4 8 16
  python train/f2/train_f2.py data/f2.bin --budget 300 --layout SSASSA --mask --seed 2

Se o treino for interrompido (Ctrl+C, queda de energia), rodar o mesmo comando retoma do último
progresso salvo (a cada --save-every minutos, em runs/f2/<nome>.parcial.pt).

O arquivo data/f2.bin vem de: zstd -dc data/lichess_db_eval.jsonl.zst |
  ./rizoma convert data/f2.bin --keep-tactical --max 30000000
"""
import argparse
import csv
import os

# Reduz a fragmentação da memória da GPU (importante com só 2 GB).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import datetime
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from data import MoveMask, PackedDataset, decode_boards, to_tensors
from models import Rizoma, describe

SCALE = 400


def flops_per_position(model, device, T):
    x = torch.zeros(1, 64, dtype=torch.long, device=device)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x, T=T)
    total = fc.get_total_flops()
    # Filtros enxadrísticos (trunk *_xadrez): a convolução 5x5 roda densa, mas só 9 dos 25 pesos
    # podem ser não nulos; conta-se o custo dos 9, como num kernel otimizado (Mathiot et al.).
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d) and hasattr(m, "mask"):
            dense = 2 * (m.in_channels // m.groups) * m.out_channels * 25 * 64
            total -= dense * 16 // 25
    return total


def losses(model, boards, policy, score, T, mask=None):
    v_logit, p_logits = model(boards, T=T)
    if mask is not None:  # só os lances possíveis concorrem na política
        p_logits = p_logits.masked_fill(~mask(boards, policy), float("-inf"))
    target = torch.sigmoid(score / SCALE)
    value_loss = F.binary_cross_entropy_with_logits(v_logit, target)
    has_move = policy >= 0
    policy_loss = F.cross_entropy(p_logits[has_move], policy[has_move]) if has_move.any() else v_logit.sum() * 0
    return value_loss, policy_loss, v_logit, p_logits


@torch.no_grad()
def evaluate(model, data, start, end, batch, device, T, mask=None):
    model.eval()
    n = correct = moves = 0
    sq_err = 0.0
    for lo in range(start, end, batch):
        boards, policy, score = to_tensors(*decode_boards(np.asarray(data.data[lo:min(lo + batch, end)])), device)
        v_logit, p_logits = model(boards, T=T)
        if mask is not None:  # a máscara não inclui o alvo na avaliação: só a geometria
            p_logits = p_logits.masked_fill(~mask(boards), float("-inf"))
        sq_err += ((torch.sigmoid(v_logit) - torch.sigmoid(score / SCALE)) ** 2).sum().item()
        has = policy >= 0
        correct += (p_logits[has].argmax(1) == policy[has]).sum().item()
        moves += has.sum().item()
        n += len(score)
    model.train()
    return correct / max(moves, 1), sq_err / max(n, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--stream", action="store_true", help="streaming (geometric propagation along rays)")
    ap.add_argument("--dense", action="store_true", help="dense dynamic connections between blocks")
    ap.add_argument("--recurrent", action="store_true", help="recurrent core")
    ap.add_argument("--layout", default=None,
                    help="sequence of blocks: S = streaming, A = attention (e.g. SSASSA); replaces --blocks")
    ap.add_argument("--collision", nargs="*", default=[], choices=["reflexao", "opostos", "propria"],
                    help="collision extensions: reflexao (partial bounce-back), "
                         "opostos (product of opposite rays), propria (ray x content of the square)")
    ap.add_argument("--stream-variant", default="completo",
                    choices=["completo", "sem_porta", "ortogonal", "sem_cavalo"],
                    help="streaming ablation: sem_porta (no learned blocking), ortogonal (ranks and files only), "
                         "sem_cavalo (no knight jumps)")
    ap.add_argument("--attn-bias", default="estatico", choices=["estatico", "dinamico"],
                    help="attention bias: estatico (learned 64x64) or dinamico (generated from the position, as in smolgen/GAB)")
    ap.add_argument("--trunk", default="padrao", choices=["padrao", "resnet", "resnet_xadrez", "mobilenet_xadrez"],
                    help="resnet: AlphaZero-style convolutional tower instead of the blocks; resnet_xadrez: the same "
                         "with the 5x5 chess kernels of Goudet et al. (knight, rook, bishop); mobilenet_xadrez: "
                         "MobileNet blocks with depthwise chess kernels (Mathiot et al.)")
    ap.add_argument("--res-blocks", type=int, default=4, help="blocks of the convolutional tower")
    ap.add_argument("--attack-maps", action="store_true",
                    help="add the exact attack maps to the input (how many pieces of each type attack each square)")
    ap.add_argument("--mask", action="store_true",
                    help="restrict the policy to the moves allowed by the board geometry (see the paper)")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=6, help="number of blocks (without --recurrent)")
    ap.add_argument("--core-blocks", type=int, default=2, help="blocks of the core (with --recurrent)")
    ap.add_argument("--T-max", type=int, default=6, help="training iterations drawn from 1 to T-max")
    ap.add_argument("--eval-T", type=int, nargs="*", default=[4], help="iterations at evaluation")
    ap.add_argument("--budget", type=float, default=300, help="training budget, in TFLOP")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val", type=int, default=20000, help="validation positions (end of the file)")
    ap.add_argument("--eval-every", type=int, default=2000, help="steps between evaluations")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--checkpoint", choices=["auto", "on", "off"], default="auto",
                    help="recompute blocks in the backward pass to save memory "
                         "(auto: on for GPUs with less than 4 GB; changes the time, not the result)")
    ap.add_argument("--out", default="runs/f2")
    ap.add_argument("--name", default=None, help="run name (default: the options switched on)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-every", type=float, default=10,
                    help="minutes between progress saves (to resume an interrupted run)")
    ap.add_argument("--fresh", action="store_true", help="ignore saved progress and start from scratch")
    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    name = args.name or describe(args)
    if args.seed != 1 and not args.name:
        name += f"_s{args.seed}"
    partial = os.path.join(args.out, f"{name}.parcial.pt")

    data = PackedDataset(args.data)
    n_train = len(data) - args.val
    model = Rizoma(args.dim, args.heads, args.blocks, args.stream, args.dense, args.recurrent,
                   args.core_blocks, layout=args.layout, collision=args.collision,
                   stream_variant=args.stream_variant, attn_bias=args.attn_bias, trunk=args.trunk,
                   res_blocks=args.res_blocks, attack_maps=args.attack_maps).to(device)
    mask = MoveMask(device) if args.mask else None
    params = sum(p.numel() for p in model.parameters())
    small_gpu = device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 4 * 2**30
    model.checkpoint = args.checkpoint == "on" or (args.checkpoint == "auto" and small_gpu)

    # Custo de treino por posição ~ 3 x custo da passada direta (ida + volta).
    t_choices = list(range(1, args.T_max + 1)) if args.recurrent else [None]
    flops = {t: flops_per_position(model, device, t) for t in t_choices}
    mean_step_flops = 3 * args.batch * sum(flops.values()) / len(flops)
    total_steps = max(1, int(args.budget * 1e12 / mean_step_flops))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = min(500, total_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(warmup, 1)) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps))))

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"{name}: {params / 1e6:.2f} M parâmetros, "
          f"{sum(flops.values()) / len(flops) / 1e6:.0f} MFLOP por posição (média), "
          f"{total_steps} passos de {args.batch} ({args.budget:g} TFLOP) em {dev_name}"
          f"{' (com checkpointing)' if model.checkpoint else ''}")

    step, used, t0, prev_minutes = 0, 0.0, time.time(), 0.0
    if os.path.exists(partial) and not args.fresh:
        state = torch.load(partial, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, used, prev_minutes = state["step"], state["used"], state["minutes"]
        torch.set_rng_state(state["torch_rng"].cpu())  # o map_location leva o estado para a GPU; ele vive na CPU
        rng = np.random.default_rng(args.seed + step)  # nova ordem de lotes a partir daqui
        print(f"retomando de {partial}: passo {step}/{total_steps} ({prev_minutes:.0f} min já feitos)")

    def save_progress():
        tmp = partial + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "step": step, "used": used,
                    "minutes": prev_minutes + (time.time() - t0) / 60, "torch_rng": torch.get_rng_state()}, tmp)
        os.replace(tmp, partial)  # troca atômica: um corte no meio não estraga o arquivo

    start_step, last_save = step, time.time()
    log_v = log_p = 0.0
    try:
        while step < total_steps:
            for rec in data.batches(args.batch, 0, n_train, rng):
                boards, policy, score = to_tensors(*decode_boards(rec), device)
                T = int(rng.choice(t_choices)) if args.recurrent else None
                value_loss, policy_loss, _, _ = losses(model, boards, policy, score, T, mask)
                loss = value_loss + policy_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                used += 3 * len(score) * flops[T]
                log_v += value_loss.item()
                log_p += policy_loss.item()
                step += 1
                if time.time() - last_save > 60 * args.save_every:
                    save_progress()
                    last_save = time.time()
                if step % 200 == 0:
                    rate = (step - start_step) * args.batch / (time.time() - t0)
                    print(f"  passo {step}/{total_steps}  valor {log_v / 200:.4f}  política {log_p / 200:.3f}  "
                          f"({rate:.0f} pos/s, {used / 1e12:.0f} TFLOP)", flush=True)
                    log_v = log_p = 0.0
                if step % args.eval_every == 0 or step >= total_steps:
                    acc, mse = evaluate(model, data, n_train, len(data), 256, device, max(args.eval_T), mask)
                    print(f"  avaliação: acerto de lance {100 * acc:.1f}%  erro de valor {mse:.5f}", flush=True)
                if step >= total_steps:
                    break
    except KeyboardInterrupt:  # Ctrl+C: salva o progresso antes de sair, para retomar depois
        save_progress()
        print(f"\ninterrompido no passo {step}/{total_steps}; progresso salvo em {partial}. "
              "Rode o mesmo comando para continuar.", flush=True)
        raise SystemExit(130)

    minutes = prev_minutes + (time.time() - t0) / 60
    ckpt = os.path.join(args.out, f"{name}.pt")
    torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt)
    results = os.path.join(args.out, "resultados.csv")
    header = ["data", "nome", "parametros_M", "MFLOP_por_posicao", "orcamento_TFLOP", "passos",
              "posicoes_M", "minutos", "T_avaliacao", "acerto_lance_pct", "erro_valor",
              "layout", "mascara", "semente"]
    if os.path.exists(results):  # arquivo de versão anterior: acrescenta as colunas novas
        with open(results, newline="") as f:
            old_rows = list(csv.reader(f))
        if old_rows and old_rows[0] != header:
            with open(results, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                for r in old_rows[1:]:
                    w.writerow(r + [""] * (len(header) - len(r)))
    new_file = not os.path.exists(results)
    with open(results, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        for T in (args.eval_T if args.recurrent else [None]):
            acc, mse = evaluate(model, data, n_train, len(data), 256, device, T, mask)
            fl = flops_per_position(model, device, T)
            print(f"final {name} (T={T}): acerto de lance {100 * acc:.2f}%  erro de valor {mse:.5f}")
            w.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), name, f"{params / 1e6:.3f}",
                        f"{fl / 1e6:.1f}", args.budget, step, f"{step * args.batch / 1e6:.2f}",
                        f"{minutes:.1f}", T if T else "", f"{100 * acc:.2f}", f"{mse:.5f}",
                        model.layout or "", "sim" if args.mask else "nao", args.seed])
    if os.path.exists(partial):
        os.remove(partial)  # terminou: o progresso parcial não é mais necessário
    print("resultados acrescentados a", results, "| modelo em", ckpt)


if __name__ == "__main__":
    main()
