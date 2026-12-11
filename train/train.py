"""Treina o tático NNUE do Rizoma com as posições convertidas por `./rizoma convert`.

Exemplo (dentro da pasta Rizoma, com o ambiente .venv ativado):
  python train/train.py data/lichess.bin --out runs/f1 --epochs 20 --epoch-size 20000000
  python train/train.py data/lichess.bin --out runs/f1b --hidden 512 --epochs 40 --epoch-size 25000000

A cada época grava runs/f1/epoca_NNN.pt, runs/f1/ultimo.pt e runs/f1/rizoma.nnue
(copie este último para a pasta do executável para o motor usá-lo).
Interromper com Ctrl+C é seguro; --resume runs/f1/ultimo.pt continua de onde parou.
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from dataset import PackedDataset, decode, to_dense
from export import export
from model import NNUE, SCALE


def target_probability(score, result, wdl):
    """Alvo em espaço de probabilidade de vitória. Com wdl > 0 mistura o resultado da partida
    (quando conhecido) com a avaliação; a base do Lichess não tem resultados."""
    p_eval = torch.sigmoid(score / SCALE)
    if wdl <= 0:
        return p_eval
    known = result != 255
    p_res = torch.where(known, result.float() / 2, p_eval)
    return (1 - wdl) * p_eval + wdl * p_res


def run_batches(model, data, start, end, args, device, rng, optimizer=None, scheduler=None, limit=None):
    training = optimizer is not None
    model.train(training)
    total, count, seen = 0.0, 0, 0
    t0 = time.time()
    with torch.set_grad_enabled(training):
        for rec in data.batches(args.batch, start, end, rng):
            idx_us, idx_them, score, result, _ = decode(rec)
            if len(score) == 0:
                continue
            x_us, x_them = to_dense(idx_us, device), to_dense(idx_them, device)
            score_t = torch.from_numpy(score).to(device)
            result_t = torch.from_numpy(result.astype(np.int64)).to(device)
            target = target_probability(score_t, result_t, args.wdl)
            pred = torch.sigmoid(model(x_us, x_them))
            loss = torch.mean((pred - target) ** 2)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                model.clip_weights()
            total += loss.item() * len(score)
            count += len(score)
            seen += len(rec)
            if training and seen % (args.batch * 200) == 0:
                rate = seen / (time.time() - t0)
                print(f"    {seen / 1e6:7.1f} M posições  perda {total / count:.6f}  "
                      f"({rate / 1e3:.0f} mil pos/s, lr {scheduler.get_last_lr()[0]:.2e})", flush=True)
            if limit and seen >= limit:
                break
    return total / max(count, 1), seen, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="arquivo .bin gerado por ./rizoma convert")
    ap.add_argument("--out", default="runs/f1", help="pasta para checkpoints e redes exportadas")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epoch-size", type=int, default=0, help="posições por época (0 = todo o conjunto de treino)")
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--hidden", type=int, default=256, help="neurônios da camada oculta (múltiplo de 32, até 1024)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wdl", type=float, default=0.0, help="peso do resultado da partida no alvo (0 a 1)")
    ap.add_argument("--val-frac", type=float, default=0.01, help="fração final do arquivo usada para validação")
    ap.add_argument("--device", default="auto", help="auto, cuda ou cpu")
    ap.add_argument("--threads", type=int, default=0, help="threads da CPU para o PyTorch (0 = padrão)")
    ap.add_argument("--resume", help="checkpoint .pt para continuar o treino")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = PackedDataset(args.data)
    n = len(data)
    n_val = max(args.batch, int(n * args.val_frac))
    n_train = n - n_val
    if n_train < args.batch:
        raise SystemExit(f"poucos dados: {n} posições")
    epoch_size = min(args.epoch_size or n_train, n_train)
    steps_per_epoch = epoch_size // args.batch
    total_steps = steps_per_epoch * args.epochs

    if args.hidden % 32 or not 32 <= args.hidden <= 1024:
        raise SystemExit("--hidden deve ser múltiplo de 32, entre 32 e 1024")
    if args.resume:  # o tamanho da rede vem do checkpoint
        args.hidden = torch.load(args.resume, map_location="cpu", weights_only=False).get("hidden", args.hidden)
    model = NNUE(args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Decaimento em cosseno até 1% da taxa inicial ao longo de todo o treino.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)))
    first_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        first_epoch = ckpt["epoch"] + 1

    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"dispositivo: {name}; rede 768 -> {args.hidden} x 2 -> 1")
    print(f"dados: {n:,} posições ({n_train:,} treino, {n_val:,} validação); "
          f"{epoch_size:,} por época, {args.epochs} épocas")

    for epoch in range(first_epoch, args.epochs + 1):
        print(f"época {epoch}/{args.epochs}")
        train_loss, seen, secs = run_batches(model, data, 0, n_train, args, device, rng,
                                             optimizer, scheduler, limit=epoch_size)
        val_loss, _, _ = run_batches(model, data, n_train, n, args, device, np.random.default_rng(0))
        print(f"  treino {train_loss:.6f}  validação {val_loss:.6f}  "
              f"({seen / secs / 1e3:.0f} mil pos/s, {secs / 60:.1f} min)", flush=True)
        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch, "hidden": model.ft.out_features,
                "val_loss": val_loss}
        torch.save(ckpt, os.path.join(args.out, f"epoca_{epoch:03d}.pt"))
        torch.save(ckpt, os.path.join(args.out, "ultimo.pt"))
        export(model, os.path.join(args.out, "rizoma.nnue"))
    print("pronto:", os.path.join(args.out, "rizoma.nnue"))


if __name__ == "__main__":
    main()
