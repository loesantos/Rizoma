# Reproducing the paper

*Streaming Along Rays: A Lattice-Boltzmann Inductive Bias for Chess Networks*

This file maps every table and figure of the paper to the command that produces it and to the
CSV file that holds its numbers. All commands run from the repository root, with the Python
environment activated. Table numbers are those of the submitted version: Tables I–VIII in the
paper, S1–S2 in the supplementary material (in the arXiv version, S1 and S2 are Tables IX and X).

## Results without retraining

The raw results behind the tables are in the repository:

| File | Written by | Contents |
| --- | --- | --- |
| `runs/f2/resultados.csv` | `train/f2/train_f2.py` | One row per training run: name, parameters, MFLOP per position, budget, steps, positions, minutes, move accuracy (%), value error, layout, mask, seed |
| `runs/f2/sondas.csv` | `train/f2/sondas.py` | One row per model, layer and probed property: AUC, test positives |
| `runs/f3/resultados.csv`, `runs/f3/resultados_v1.csv` | `train/f3/train_f3.py` | NNUE correction (H4): validation error, ordering, spread (multi-PV and one-PV data) |
| `runs/selfplay/resultados.csv` | `tests/selfplay.py` | One row per match: engines, options, limit, wins / draws / losses, Elo and 95% interval |

Column names are in Portuguese: `nome` = name, `orcamento_TFLOP` = budget, `posicoes_M` =
positions (millions), `minutos` = minutes, `acerto_lance_pct` = move accuracy, `erro_valor` =
value error, `mascara` = mask (`sim` = yes), `semente` = seed, `vitorias / empates / derrotas`
= wins / draws / losses, `pontos_pct` = score, `motor_a / motor_b` = engines, `opcoes_a / opcoes_b`
= UCI options, `limite` = time or node limit, `partidas` = games, `conceito` = probed property,
`camada` = layer.

Run names are also in Portuguese: `escoamento` = streaming, `mascara` = with move mask,
`_s2` = second seed, `ref_` = external baseline, `viesdinamico` = dynamic attention bias,
`ataques` = attack maps, `resnet` = residual CNN, `hibrido` = hybrid, `ablacao_sem_porta` = no
learned blocking, `ablacao_ortogonal` = ranks and files only, `ablacao_sem_cavalo` = no knight
jumps, `colisao_reflexao / opostos / propria` = collision extensions (partial bounce-back,
product of opposite rays, ray × square content), `conexoes` = dense connections, `recorrente` =
recurrent core, `xadrez` = chess kernels (Goudet et al.).

## Environment

- Training: one NVIDIA GeForce MX130 (2 GB), PyTorch with CUDA, Python 3.12. Activation
  checkpointing is switched on automatically on GPUs with less than 4 GB.
- Engine matches: Intel Core i5-1035G1, one thread per engine (the default of both engines). Stockfish 16 from the Linux
  distribution (`/usr/games/stockfish`).
- Python packages: `torch`, `numpy`, `chess` (python-chess), `matplotlib`.
- Build: `g++ -std=c++17 -O3 -march=native -pthread src/*.cpp -o rizoma`.

## Data

Download `lichess_db_eval.jsonl.zst` from <https://database.lichess.org/#evals> into `data/`
and convert it:

```bash
zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convert data/f2.bin --keep-tactical --max 30000000
```

This keeps evaluations of depth ≥ 16, drops mate scores and irregular positions, keeps
positions in check and those whose best move is tactical, and shuffles. The last 20,000
positions of `data/f2.bin` are the validation set. The Lichess database grows every month, so
a later download gives a different set of 30 million positions and numbers that differ
slightly from the paper's.

## Strategist experiments (Section VI)

Each run appends one row to `runs/f2/resultados.csv` and saves `runs/f2/<name>.pt`. A 300 TFLOP
run takes 26 to 63 minutes on the MX130, a 1500 TFLOP run about four hours, a 4500 TFLOP run 8
to 11 hours. The queues (`train/f2/fila.py`) run a list of experiments unattended, skip those
already finished and resume interrupted runs.

| Paper | Rows of `runs/f2/resultados.csv` | Command |
| --- | --- | --- |
| Table I (ideas, no mask, 300 TFLOP) | `transformer`, `escoamento`, `conexoes`, `recorrente`, `escoamento+conexoes+recorrente` | `python train/f2/train_f2.py data/f2.bin --budget 300` with nothing, `--stream`, `--dense`, `--recurrent --eval-T 2 4 8 16`, or `--stream --dense --recurrent --eval-T 2 4 8 16` |
| Table II (move mask, layouts, seeds) | `transformer_mascara*`, `escoamento_SASASA_mascara*`, `escoamento_SSASSA_mascara`, `escoamento_SSSSSS_mascara` | `python train/f2/fila.py data/f2.bin` (queue `f2`) |
| Table III (baselines) | `ref_transformer_viesdinamico_mascara`, `ref_resnet_mascara`, `ref_transformer_ataques_mascara`, `hibrido_SASASA_viesdinamico_mascara*`, `ref_resnet_xadrez_mascara*`, `ref_mobilenet_xadrez_mascara*` | `python train/f2/fila.py data/f2.bin referencias`, `... hibrido` and `... xadrez` (chess kernels; the CSV stores all 25 weights of each 5×5 filter, the table counts the 9 active ones) |
| Table IV (ablation and extensions) | `ablacao_*`, `colisao_*` | `python train/f2/fila.py data/f2.bin referencias`, `... referencias2` (second seeds) and `... colisao` |
| Table V and Fig. 2 (longer training) | `transformer_1500`, `escoamento_1500`, `escoamento_melhor_mascara_1500`, `ref_*_1500`, `hibrido_*_1500`, `*_4500` | `train_f2.py --budget 1500` (with and without `--stream`), queues `f2` (last run), `referencias2`, `hibrido` and `4500` |
| Paired comparison at 4500 TFLOP (Section VI-E) | — | `python train/f2/verifica_parecer.py data/f2.bin` (also counts validation positions in check and targets outside the mask) |

The `4500` queue is meant to run in several sessions: Ctrl+C saves the progress and the same
command resumes it. Each resumption draws a new data order, so a resumed run repeats some
batches (about 9% for streaming and 6% for the dynamic-bias transformer in the paper's runs).

Fig. 2 is drawn in LaTeX (pgfplots) from the numbers of Tables II, III and V.

## Probes and transmission (Section VI-F and Discussion)

| Paper | Output | Command |
| --- | --- | --- |
| Table VI (linear probes) | `runs/f2/sondas.csv` | `python train/f2/sondas.py data/f2.bin` (a few minutes per model on the GPU; needs the `.pt` files of Tables II–V) |
| Fig. 3 (learned transmission) | `paper/figures/transmission.pdf` | `python train/f2/figura_transmissao.py runs/f2/escoamento_melhor_mascara_1500.pt <games.pgn> transmission.pdf` |

Fig. 3 averages over positions from a PGN file of engine games (one position every 4 plies
from ply 10). The paper used the 100 games of a match between this engine and the Conexo
engine; any set of games of similar strength gives a similar figure.

## The strategist inside the engine (Section VII)

Export the 1500 TFLOP network and check that C++ and PyTorch agree:

```bash
python train/f2/export_f2.py runs/f2/escoamento_melhor_mascara_1500.pt rizoma.strat
python tests/check_strategist.py runs/f2/escoamento_melhor_mascara_1500.pt
```

Each match appends a row to `runs/selfplay/resultados.csv`.

| Paper | Command |
| --- | --- |
| Table VII, root move ordering | `python tests/selfplay.py ./rizoma ./rizoma --opt-b Strategist=false --movetime 200 --games 200` |
| Table VII, ordering below the root | `python tests/selfplay.py ./rizoma ./rizoma --opt-a StrategistPly=3 --movetime 200 --games 200` |
| Table VII, clock guided by agreement | `python tests/selfplay.py ./rizoma ./rizoma --opt-a StrategistTime=true --tc 10+0.1 --games 200` |
| Table VII, NNUE conditioning | see below |

The first two rows of Table VII were measured before the CSV log existed (it starts on
3 December 2026), with the earlier, slower strategist implementation; the other two rows are in
the CSV.

**NNUE conditioning (Table VIII and last row of Table VII):**

```bash
zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convertpv data/f3_mpv.bin --min-lines 2 --per-root 2 --max 3000000
python train/f3/train_f3.py data/f3_mpv.bin --ranks 0,v,8          # -> runs/f3/resultados.csv
python tests/check_hyper.py data/f3_mpv.bin runs/f3/correcao_posto8.pt
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 \
    --opt-a StrategistNNUE=true --opt-a HyperFile=runs/f3/rizoma_posto8.hyper \
    --opt-b StrategistNNUE=true --opt-b HyperFile=runs/f3/rizoma_posto0.hyper
```

The one-PV columns of Table VIII come from an earlier run on data with one line per root
(`runs/f3/resultados_v1.csv`).

## Supplementary material

| Paper | Command |
| --- | --- |
| Table S1, first group | `python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 --opt-b SEE=false --opt-b IIR=false --opt-b Improving=false --opt-b HistoryLMR=false --opt-b CounterMove=false --opt-b QSearchTT=false` |
| Table S1, second group | `python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 --opt-b Singular=false --opt-b ContHistory=false --opt-b NullMoveEval=false` |
| Table S1, third group | build version 0.8 as `rizoma08`, then `python tests/selfplay.py ./rizoma ./rizoma08 --movetime 200 --games 200` |
| Table S2 and Section S3, baseline (H=512, the default `rizoma.nnue`) | `python tests/selfplay.py ./rizoma /usr/games/stockfish --movetime 200 --nodes-b 8000 --games 400` |
| Section S3, H=768 network | the same with `--opt-a EvalFile=rizoma768.nnue` |
| Table S2, each change | the baseline command with `--opt-a` switching the change off (for example `--opt-a Strategist=false`, or `--opt-a Singular=false --opt-a ContHistory=false --opt-a NullMoveEval=false`) |

Each row of Table S2 is the difference between two of these 400-game matches; the interval
combines the two intervals in quadrature. The NNUE size comparison in Section S2 (H=256 against
H=512) was measured before the CSV log existed.

## Statistics

`tests/selfplay.py` plays each random opening twice, with colours reversed, and computes the
Elo difference and its 95% interval from the game results, treating games as independent.
Move accuracy is measured on the 19,998 validation positions that have a target move.
