# Rizoma

*[Versão em português: LEIAME.md](LEIAME.md)*

An open-source chess engine with neural networks, built to play well on a laptop.

The name comes from Deleuze and Guattari's rhizome, a structure in which any point can connect
to any other. The central idea of the project is a network in which information propagates
across the board along the lines on which the pieces move, every layer can read from all the
previous ones, and the network decides how long to think about each position.

**Reproducing the paper:** see [REPRODUCING.md](REPRODUCING.md), which maps every table and
figure to the command that produces it and to the CSV file with its numbers.

Code comments and some command-line values (for example `--stream-variant sem_porta`) are in
Portuguese; the meaning of each value is given below and in `--help`.

## Current status: phases F1 and F2 done, F3 in progress

- **Core (F0):** bitboards with magic bitboards; move generator validated by perft
  (20 reference positions) and against python-chess; alpha-beta search (PVS) with iterative
  deepening, aspiration windows, quiescence search, transposition table, null move, LMR,
  killers and history; UCI protocol.
- **NNUE (F1):** a 768 → 256 or 512 (×2 perspectives) → 1 network, with a move-by-move
  incremental accumulator and integer weights. The engine loads `rizoma.nnue` from its own
  folder if present, otherwise it uses the classical evaluation. The first network beat the
  classical evaluation by +37 =1 −2 and Stockfish 16 at `UCI_Elo` 2600 with 82.5% of the
  points (200 ms per move).
- **Data and training:** a converter for the Lichess evaluation database and a PyTorch trainer.
- **Strategist (F2):** experimental models in `train/f2/` (see the section below). The winner,
  alternating streaming and attention blocks (SASASA), predicts the best move in 43% of the
  validation positions at 1500 TFLOP, against 33% for a transformer of the same cost.
- **Two brains (F3):** the engine loads `rizoma.strat` (the strategist) from its own folder and
  uses its policy to order the root moves (about 3.5 ms per evaluation, with AVX2).

## Download and build

Requires git and g++ (or clang++) with C++17.

```bash
git clone https://github.com/loesantos/Rizoma.git
cd Rizoma
g++ -std=c++17 -O3 -march=native -pthread src/*.cpp -o rizoma
```

The repository includes the evaluation network (`rizoma.nnue`) and the strategist
(`rizoma.strat`), which the engine loads from its own folder. The executable is optimised for
the processor of the machine that builds it; to use it on another computer, build it there.
Training data and training checkpoints are not in the repository; the training sections below
explain how to produce them.

## Playing in PiChess

[PiChess](https://github.com/loesantos/PiChess) is a simple browser interface for playing
against Rizoma, against [Conexo](https://github.com/loesantos/Conexo) (another engine by the
same author), or for watching the two play each other. It finds the engines by itself when
the folders sit side by side:

```bash
mkdir chess && cd chess
git clone https://github.com/loesantos/PiChess.git
git clone https://github.com/loesantos/Rizoma.git
git clone https://github.com/loesantos/Conexo.git
(cd Rizoma && g++ -std=c++17 -O3 -march=native -pthread src/*.cpp -o rizoma)
(cd Conexo && make -j4)
python3 PiChess/pichess.py
```

In any other UCI interface, give the path of the `rizoma` executable.

UCI options: `Hash` (MB), `EvalFile` (network file; `none` = classical evaluation).

`MultiPV` (1 to 16, default 1) shows the best lines, each on an `info ... multipv k` line: at
every depth, line k is searched without the moves that head the previous lines. PiChess uses
it for analysis. With the default of 1 the search is identical to the single-line search (same
nodes, same move); with more lines each depth costs more, so it is not meant for play.

## Training the network (phase F1)

The commands below run inside the Rizoma folder. Training uses the Python environment in
`.venv` with PyTorch 2.14 + CUDA 12.6 (the last version with ready support for the MX130).

**1. Convert the Lichess database** (`lichess_db_eval.jsonl.zst` in `data/`):

```bash
sudo apt install zstd          # if not installed yet
zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convert data/lichess.bin --max 100000000
```

Each position takes 32 bytes: 100 million positions take 3.2 GB, and the conversion needs as
much free space again for the temporary files of the shuffle. Without `--max`, the converter
uses the whole database. Other option: `--min-depth D` (default 16). The final report confirms
from which side the evaluations are given (it should say "OK").

To test the whole pipeline before using the real database:
`python tests/make_fake_lichess.py 200000 > data/fake.jsonl` and
`./rizoma convert data/fake.bin < data/fake.jsonl`.

**2. Train:**

```bash
source .venv/bin/activate
python train/train.py data/lichess.bin --out runs/f1 --epochs 20 --epoch-size 20000000
```

After each epoch the trainer prints the loss and speed and writes `runs/f1/ultimo.pt` (latest
checkpoint) and `runs/f1/rizoma.nnue`. It can be stopped with Ctrl+C and resumed with
`--resume runs/f1/ultimo.pt`. Without a GPU, use `--device cpu`.
For a larger network: `--hidden 512` or `--hidden 768` (a multiple of 32, up to 1024; the
engine reads the size from the network file).

**3. Check and install the network:**

```bash
python tests/check_nnue.py ./rizoma runs/f1/ultimo.pt   # engine and PyTorch must agree
python train/export.py runs/f1/ultimo.pt rizoma.nnue     # the engine now uses the network
```

**4. Measure:**

```bash
# NNUE against the classical evaluation (the F1 gate)
python tests/selfplay.py ./rizoma ./rizoma --opt-b EvalFile=none --games 200 --movetime 100

# against Stockfish limited by Elo
python tests/selfplay.py ./rizoma /usr/games/stockfish --games 60 --movetime 200 \
    --opt-b UCI_LimitStrength=true --opt-b UCI_Elo=1800
```

## Phase F2: the Rizoma strategist (experiments)

The models are in `train/f2/models.py`. With no option, the model is a reference transformer
(64 tokens, one per square); each idea of the project can be switched on separately:

| Option | Idea | Hypothesis |
| --- | --- | --- |
| `--stream` | Geometric propagation: populations that stream along the rays, blocked by pieces | H1 |
| `--dense` | Rhizomatic connections: each block reads a dynamic mixture of all previous ones | H2 |
| `--recurrent` | Recurrent core, with the number of iterations T chosen at evaluation | H3 |

All models learn a value and a policy (the best move). For a fair comparison, every run gets
the same compute budget (`--budget`, in training TFLOP), not the same number of steps. Results
are appended to `runs/f2/resultados.csv`.

```bash
# data with the best move of each position (keeps checks and tactical moves)
zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convert data/f2.bin --keep-tactical --max 30000000

python train/f2/train_f2.py data/f2.bin --budget 300
python train/f2/train_f2.py data/f2.bin --budget 300 --stream
python train/f2/train_f2.py data/f2.bin --budget 300 --dense
python train/f2/train_f2.py data/f2.bin --budget 300 --recurrent --eval-T 2 4 8 16
python train/f2/train_f2.py data/f2.bin --budget 300 --stream --dense --recurrent --eval-T 2 4 8 16
```

Useful options: `--mask` restricts the policy to the moves allowed by the board geometry (see
the paper for the exact rule); `--layout` sets the sequence of blocks (`S` = streaming,
`A` = attention, for example `SSASSA`); `--seed` changes the seed.

To leave a series of experiments running unattended (about 7 hours on the MX130):

```bash
python train/f2/fila.py data/f2.bin
```

The queue (`fila` = queue) logs its progress to `runs/f2/fila.log`, moves on if an experiment
fails, skips experiments already finished (so it can be stopped and resumed) and, for the long
run at the end, picks the block layout that did best in the short runs.

Extensions of the streaming collision (`--collision`, one or more): `reflexao` (partial
bounce-back: the blocked fraction of a ray returns along the opposite direction; with 7 steps,
only echoes from pieces up to 3 squares away return in time), `opostos` (product of what
arrives from opposite directions) and `propria` (each ray multiplied by a projection of the
square's own content). Without the option, the network is unchanged. The `colisao` queue tests
the three, one at a time, with two seeds (about 5 hours):

```bash
python train/f2/fila.py data/f2.bin colisao
```

Networks with these extensions cannot yet be exported to the engine.

For the paper, the `referencias` queue (about 4 hours) measures what each ingredient of
streaming contributes and compares with external baselines, all with the mask and 300 TFLOP:
`--stream-variant sem_porta | ortogonal | sem_cavalo` (no blocking, ranks and files only, no
knight jumps), `--attn-bias dinamico` (transformer with an attention bias generated from the
position, as in smolgen/GAB), `--trunk resnet` (AlphaZero-style convolutional tower) and
`--attack-maps` (transformer given the exact attack maps, that is, the geometry ready-made).

```bash
python train/f2/fila.py data/f2.bin referencias
```

The `xadrez` queue trains convolutional networks with the chess kernels of Goudet, Joshi and
Cazenave (5×5 filters restricted to the moves of a knight, rook or bishop): `--trunk resnet_xadrez`
(the residual tower above with these filters) and `--trunk mobilenet_xadrez --res-blocks 8`
(MobileNet blocks with depthwise chess kernels, as in Mathiot, Goudet and Cazenave), two seeds
each. The MobileNet is slow on the MX130: about 8 hours per run.

```bash
python train/f2/fila.py data/f2.bin xadrez
```

`tests/test_stream.py` checks that geometric propagation reproduces exactly the squares
attacked by rooks, bishops and queens; `tests/test_mask.py` checks the move mask against
python-chess.

## Phase F3: the strategist inside the engine

The strategist trained in F2 runs in C++ (`src/strategist.*`, float32, one position at a time).
To export it and check that C++ gives the same result as PyTorch:

```bash
python train/f2/export_f2.py runs/f2/escoamento_melhor_mascara_1500.pt rizoma.strat
python tests/check_strategist.py runs/f2/escoamento_melhor_mascara_1500.pt
```

UCI options:

| Option | Default | What it does |
| --- | --- | --- |
| `StrategistFile` | `rizoma.strat` | Strategist file (`none` switches it off) |
| `Strategist` | `true` | Orders the root moves by the strategist's policy |
| `StrategistLMR` | `false` | At the root, reduces the moves it prefers less, and those it rejects more |
| `StrategistTime` | `false` | With a clock: thinks less when search and strategist agree (on a stable move), more when the search insists on a move it rejects |
| `StrategistPly` | `0` | Also orders the nodes of the principal variation up to this distance from the root, with at most ~10% of the planned time |

```bash
# with and without the strategist, same time per move (its cost is included)
python tests/selfplay.py ./rizoma ./rizoma --opt-b Strategist=false --movetime 200 --games 200

# against full-strength Stockfish at fixed nodes (separate limit for engine B)
python tests/selfplay.py ./rizoma <stockfish> --movetime 200 --nodes-b 20000 --games 200

# strategist-guided time: needs a clock (with fixed time per move there is nothing to save)
python tests/selfplay.py ./rizoma ./rizoma --opt-a StrategistTime=true --tc 10+0.1 --games 200

# strategist also at the nodes of the principal variation, up to 3 plies below the root
python tests/selfplay.py ./rizoma ./rizoma --opt-a StrategistPly=3 --movetime 200 --games 200
```

Ordering the root by the strategist gained +30 Elo in self-play (200 games, equal time; 95%
interval −6 to +66) and the same +30 against Stockfish 16 (400 games; −7 to +68).

### Step 3: the strategist corrects the NNUE output (hypothesis H4)

At every move, the strategist summarises the root into a context vector, and a small network
turns that context into a low-rank correction of the NNUE output weights. The corrected layer
is used for every leaf of that search. It costs one strategist evaluation per move; the NNUE
accumulator does not change. There is one correction for positions where the root side is to
move and another for the opponent's.

Data: along the principal variation of a deep search the evaluation does not change, so the
quiet positions 1 to 8 plies ahead receive the root's evaluation.

First attempt (one line per root): the validation error fell by 14% with the context against
4% for a fixed correction, but it lost in play (−31 Elo against the fixed correction). Since
all positions of a root had the same target, the correction learned to pull everything towards
the root's value and flattened the differences between moves (spread 0.74). The data therefore
now use several lines per position (multi-PV), each with its own evaluation, and validation
measures whether the correction orders the positions of the same root better.

```bash
# 1. pairs with several lines per root
zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convertpv data/f3_mpv.bin --min-lines 2 --per-root 2 --max 3000000

# 2. train the control (0), the level shift (v) and the context correction (8)
python train/f3/train_f3.py data/f3_mpv.bin --ranks 0,v,8

# 3. check the engine against PyTorch
python tests/check_hyper.py data/f3_mpv.bin runs/f3/correcao_posto8.pt

# 4. match: context correction against the fixed correction
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 \
    --opt-a StrategistNNUE=true --opt-a HyperFile=runs/f3/rizoma_posto8.hyper \
    --opt-b StrategistNNUE=true --opt-b HyperFile=runs/f3/rizoma_posto0.hyper
```

| Option | Default | What it does |
| --- | --- | --- |
| `HyperFile` | `rizoma.hyper` | Correction file (`none` switches it off) |
| `StrategistNNUE` | `false` | Applies the correction in every search |

## Search techniques (versions 0.7 to 0.9)

Besides check extensions, reverse futility pruning, null move, late-move pruning, futility
pruning and late-move reductions, which were already there, version 0.7 adds six techniques.
Each has its own UCI option (all on by default), so its contribution can be measured by
switching it off:

| Option | What it does |
| --- | --- |
| `SEE` | Static exchange evaluation: captures that lose material go to the end of the move order; losing exchanges are pruned in quiescence and at low depth |
| `IIR` | Internal iterative reduction: without a table move, search one ply less |
| `Improving` | Prunes more when the evaluation got worse than two plies earlier |
| `HistoryLMR` | The move's history adjusts the late-move reduction |
| `CounterMove` | The refutation of the opponent's previous move comes right after the killers |
| `QSearchTT` | Quiescence search probes the transposition table |
| `Singular` | (0.8) Extends the table move when, without it, no other comes close; multi-cut when several refute |
| `ContHistory` | (0.8) Continuation history: which move tends to be good after the opponent's previous move |
| `NullMoveEval` | (0.8) The null move reduces more the further the evaluation is above beta |
| `TTEval` | (0.9) If the table holds a bound that contradicts the static evaluation, pruning uses the bound |

In 0.9 the transposition table moved to buckets of 4 entries per cache line (before, a
collision erased the entry) and stores the static evaluation, which is not recomputed within the
same search. Since these changes have no option, the test is against the previous executable:

```bash
cp rizoma rizoma08            # before building 0.9
g++ -std=c++17 -O3 -march=native -pthread src/*.cpp -o rizoma
python tests/selfplay.py ./rizoma ./rizoma08 --movetime 200 --games 200
```

```bash
# all on against all off
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 \
    --opt-b SEE=false --opt-b IIR=false --opt-b Improving=false \
    --opt-b HistoryLMR=false --opt-b CounterMove=false --opt-b QSearchTT=false
# the 0.8 group
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 \
    --opt-b Singular=false --opt-b ContHistory=false --opt-b NullMoveEval=false
# contribution of one technique: all on against all but that one
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 --opt-b SEE=false
```

## Extra commands of the executable

| Command | What it does |
| --- | --- |
| `./rizoma bench 9` | Fixed-depth search on 8 positions; prints nodes and speed |
| `./rizoma perft 5` | Counts the positions up to the given depth |
| `./rizoma convert out.bin` | Converts the Lichess database (read from standard input) |
| `d` | Shows the board and the FEN |
| `eval` | Classical evaluation and, if a network is loaded, the NNUE's |
| `nnuecheck` | Checks the incremental accumulator against a full recomputation |
| `strat` | Value and score of each move according to the strategist |
| `see <move> <threshold>` | 1 if the static exchange of the move gains at least the threshold |
| `hyper <FEN>` | NNUE evaluation of the given position, without and with the correction computed from the current position |

## Tests

```bash
python tests/perft_test.py ./rizoma               # perft on the reference positions
python tests/compare_python_chess.py ./rizoma     # random positions against python-chess
python tests/selfplay.py ./rizoma --games 10      # complete games, checked move by move
python tests/check_nnue.py ./rizoma runs/f1/ultimo.pt
python tests/test_stream.py                       # geometric propagation = real attacks
python tests/test_mask.py                         # move mask = pseudo-legal moves
python tests/check_strategist.py runs/f2/escoamento_melhor_mascara_1500.pt  # C++ = PyTorch
python tests/check_multipv.py ./rizoma           # distinct lines, in order, bestmove = line 1
```

## Layout

| File | Contents |
| --- | --- |
| `src/types.h`, `src/bitboard.*` | Basic types, attack tables and magic bitboards |
| `src/position.*` | Board, FEN, Zobrist keys, make/unmake, NNUE accumulator |
| `src/movegen.*` | Move generation and perft |
| `src/eval.*` | Classical evaluation and the choice between it and the NNUE |
| `src/nnue.*` | NNUE: file loading, accumulator, evaluation |
| `src/strategist.*` | The F2 strategist in C++: streaming and attention blocks |
| `src/hyper.*` | Root-conditioned correction of the NNUE output layer (F3, step 3) |
| `src/search.*`, `src/tt.*` | Search and transposition table |
| `src/packed.h`, `src/convert.cpp` | Binary training format and Lichess converter |
| `src/uci.*` | UCI protocol and extra commands |
| `train/` | NNUE trainer in PyTorch (`dataset.py`, `model.py`, `train.py`, `export.py`) |
| `train/f2/` | F2 strategist: data, models, experiments, probes and figures |
| `train/f3/` | F3 correction of the NNUE (hypothesis H4) |
| `tests/` | Perft, comparison with python-chess, matches, NNUE and strategist checks |
| `runs/f2/resultados.csv`, `runs/f2/sondas.csv`, `runs/f3/resultados.csv`, `runs/selfplay/resultados.csv` | Raw results behind the paper's tables (see [REPRODUCING.md](REPRODUCING.md)) |

## Roadmap

| Phase | Content | Gate |
| --- | --- | --- |
| F0 | Classical core in C++ | correct perft, error-free games (done) |
| F1 | NNUE tactician trained on the laptop GPU with Lichess evaluations | NNUE beats the classical evaluation (done) |
| F2 | Miniature Rizoma strategist: geometric propagation, connections across all layers, recurrent core | hypotheses H1 to H3 (done: H1 confirmed) |
| F3 | Two brains: the strategist, at the root, guides the NNUE search (first step: move ordering) | hypothesis H4 |
| F4 | Self-play and refinement | ongoing |

## License

GPL-3.0-or-later. See `LICENSE`.
