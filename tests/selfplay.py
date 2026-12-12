#!/usr/bin/env python3
"""Matches between two UCI engines, checked move by move with python-chess, with an Elo estimate.

Examples:
  # the engine against itself (checks legality and game termination)
  python3 tests/selfplay.py ./rizoma --games 10

  # with and without the strategist, 200 ms per move
  python3 tests/selfplay.py ./rizoma ./rizoma --opt-b Strategist=false --movetime 200 --games 200

  # against full-strength Stockfish limited to 8000 nodes per move
  python3 tests/selfplay.py ./rizoma /usr/games/stockfish --movetime 200 --nodes-b 8000 --games 400

  # with a clock (10 s per game + 0.1 s per move)
  python3 tests/selfplay.py ./rizoma ./rizoma --opt-a StrategistTime=true --tc 10+0.1 --games 200

Each pair of games starts from the same random opening, with colours reversed. The Elo difference
is engine A's relative to engine B, with a 95% interval; each match appends a row to
runs/selfplay/resultados.csv. Requires: pip install chess

(Em português:)
Partidas entre dois motores UCI, conferidas pelo python-chess, com estimativa de Elo.

Exemplos:
  # Rizoma contra si mesmo (verifica legalidade e término das partidas)
  python3 tests/selfplay.py ./rizoma --games 10

  # Rizoma contra o Stockfish limitado a 1800 de Elo
  python3 tests/selfplay.py ./rizoma /usr/games/stockfish --games 60 --movetime 200 \\
      --opt-b UCI_LimitStrength=true --opt-b UCI_Elo=1800

  # Rizoma com NNUE contra Rizoma com avaliação clássica
  python3 tests/selfplay.py ./rizoma ./rizoma --opt-b EvalFile=none --games 200

  # Com relógio (10 s por partida + 0,1 s por lance): testa também o controle de tempo
  python3 tests/selfplay.py ./rizoma ./rizoma --opt-a StrategistTime=true --tc 10+0.1 --games 200

  # Duas redes com o mesmo número de nós por lance (só a qualidade da avaliação conta)
  python3 tests/selfplay.py ./rizoma ./rizoma --opt-a EvalFile=runs/f1b/rizoma.nnue --nodes 50000 --games 200

Cada par de partidas começa da mesma abertura aleatória, com as cores trocadas.
A diferença de Elo é do motor A em relação ao B, com intervalo de 95%.
Requer: pip install chess
"""
import argparse
import csv
import datetime
import math
import os
import random
import time

import chess
import chess.engine


def parse_options(pairs):
    options = {}
    for pair in pairs or []:
        name, _, value = pair.partition("=")
        options[name.strip()] = value.strip()
    return options


def open_engine(path, options):
    engine = chess.engine.SimpleEngine.popen_uci(path)
    if options:
        engine.configure(options)
    return engine


GRACE = 0.1  # segundos de tolerância no relógio (atraso da comunicação entre processos)


class GameError(Exception):
    """Falha de um motor no meio da partida, com a posição em que aconteceu."""

    def __init__(self, engine, board, cause):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.engine, self.board, self.cause = engine, board, cause


def play(white, black, opening, limit, tc=None):
    """Joga uma partida. Com tc = (base, inc) em segundos, cada lado tem relógio próprio;
    quem estoura o tempo perde. Devolve (resultado, tabuleiro, motivo ou None)."""
    board = chess.Board()
    for uci in opening:
        board.push_uci(uci)
    engines = {chess.WHITE: white, chess.BLACK: black}
    clock = {chess.WHITE: tc[0], chess.BLACK: tc[0]} if tc else None
    while not board.is_game_over(claim_draw=True) and board.ply() < 400:
        side = board.turn
        if tc:
            limit = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                       white_inc=tc[1], black_inc=tc[1])
        t0 = time.perf_counter()
        lim = limit.get(engines[side], limit.get(None)) if isinstance(limit, dict) else limit
        try:
            result = engines[side].play(board, lim)
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError) as e:
            raise GameError(engines[side], board, e) from e
        if tc:
            clock[side] -= time.perf_counter() - t0
            if clock[side] < -GRACE:
                return ("0-1" if side == chess.WHITE else "1-0"), board, "TEMPO_ESGOTADO"
            clock[side] = max(clock[side], 0.0) + tc[1]
        if result.move is None or result.move not in board.legal_moves:
            raise GameError(engines[side], board, RuntimeError(f"lance ilegal {result.move}"))
        board.push(result.move)
    return board.result(claim_draw=True), board, None


def elo_estimate(wins, draws, losses):
    n = wins + draws + losses
    score = (wins + 0.5 * draws) / n
    # Desvio padrão da média dos resultados (1, 0,5, 0) por partida.
    var = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score ** 2) / n
    se = math.sqrt(var / n)

    def elo(s):
        s = min(max(s, 1e-3), 1 - 1e-3)
        return -400 * math.log10(1 / s - 1)

    return elo(score), elo(score - 1.96 * se), elo(score + 1.96 * se), score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", help="engine A")
    ap.add_argument("opponent", nargs="?", help="engine B (default: engine A itself)")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--movetime", type=int, default=100, help="milliseconds per move")
    ap.add_argument("--nodes", type=int, default=0,
                    help="nodes per move instead of time (compares evaluations without the effect of speed)")
    ap.add_argument("--tc", help="clock per game, BASE+INCREMENT in seconds (e.g. 10+0.1)")
    ap.add_argument("--movetime-b", type=int, default=0, help="milliseconds per move for engine B only")
    ap.add_argument("--nodes-b", type=int, default=0,
                    help="nodes per move for engine B only (e.g. full-strength Stockfish at fixed nodes)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--opt-a", action="append", help="UCI option for engine A, NAME=VALUE (repeatable)")
    ap.add_argument("--opt-b", action="append", help="UCI option for engine B, NAME=VALUE (repeatable)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    a = open_engine(args.engine, parse_options(args.opt_a))
    b = open_engine(args.opponent or args.engine, parse_options(args.opt_b))
    name_a = a.id.get("name", "A")
    name_b = b.id.get("name", "B")
    tc = None
    if args.tc:
        base, _, inc = args.tc.partition("+")
        tc = (float(base), float(inc or 0))
    wins = draws = losses = timeouts = errors = 0
    interrupted = False
    t0 = time.time()
    errlog = os.path.join(os.path.dirname(os.path.normpath(RESULTS)), "erros.log")
    try:
        for g in range(args.games):
            if g % 2 == 0:  # nova abertura aleatória de 4 meios-lances
                board = chess.Board()
                opening = []
                for _ in range(4):
                    m = rng.choice(list(board.legal_moves))
                    opening.append(m.uci())
                    board.push(m)
            a_white = g % 2 == 0
            limit = chess.engine.Limit(nodes=args.nodes) if args.nodes else chess.engine.Limit(time=args.movetime / 1000)
            if args.nodes_b or args.movetime_b:  # limite próprio para o motor B
                limit_b = (chess.engine.Limit(nodes=args.nodes_b) if args.nodes_b
                           else chess.engine.Limit(time=args.movetime_b / 1000))
                limit = {a: limit, b: limit_b}
            try:
                res, final, special = play(a if a_white else b, b if a_white else a, opening, limit, tc)
            except GameError as e:
                # Um motor caiu ou deu lance ilegal: registra a posição, reabre os motores e segue.
                errors += 1
                who = name_a if e.engine is a else name_b
                os.makedirs(os.path.dirname(errlog), exist_ok=True)
                with open(errlog, "a") as f:
                    f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} partida {g + 1}: {who}: "
                            f"{e}\n  FEN {e.board.fen()}\n  lances {' '.join(m.uci() for m in e.board.move_stack)}\n")
                print(f"partida {g + 1:3}: ERRO em {who} ({e}); posição gravada em {errlog}; partida descartada",
                      flush=True)
                if errors > 5:
                    print("mais de 5 erros: interrompendo", flush=True)
                    break
                for eng in (a, b):
                    try:
                        eng.quit()
                    except Exception:
                        pass
                a = open_engine(args.engine, parse_options(args.opt_a))
                b = open_engine(args.opponent or args.engine, parse_options(args.opt_b))
                continue
            timeouts += special is not None
            pts_white = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
            pts_a = pts_white if a_white else 1 - pts_white
            wins += pts_a == 1.0
            draws += pts_a == 0.5
            losses += pts_a == 0.0
            outcome = final.outcome(claim_draw=True)
            reason = special or (outcome.termination.name if outcome else "LIMITE_DE_LANCES")
            print(f"partida {g + 1:3}: A de {'brancas' if a_white else 'pretas '} {res:7} {reason:22} "
                  f"{final.ply():3} meios-lances | A: +{wins} ={draws} -{losses}", flush=True)
    except KeyboardInterrupt:  # Ctrl+C: guarda o que já foi jogado
        interrupted = True
        print("\ninterrompido: guardando o resultado parcial", flush=True)
    finally:
        for eng in (a, b):
            try:
                eng.quit()
            except Exception:
                pass

    n = wins + draws + losses
    if n:
        elo, lo, hi, score = elo_estimate(wins, draws, losses)
        print(f"\nA = {name_a}\nB = {name_b}")
        print(f"resultado de A: +{wins} ={draws} -{losses}  ({100 * score:.1f}% dos pontos, {n} partidas, "
              f"{time.time() - t0:.0f} s)")
        print(f"diferença de Elo de A sobre B: {round(elo):+d}  (intervalo de 95%: {round(lo):+d} a {round(hi):+d})")
        if tc:
            print(f"partidas perdidas por tempo: {timeouts}")
        if errors:
            print(f"partidas descartadas por erro de motor: {errors} (detalhes em {errlog})")
        save_result(args, name_a, name_b, wins, draws, losses, score, elo, lo, hi, timeouts, time.time() - t0,
                    errors, interrupted)


RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "selfplay", "resultados.csv")


def save_result(args, name_a, name_b, wins, draws, losses, score, elo, lo, hi, timeouts, seconds, errors=0,
                interrupted=False):
    """Acrescenta uma linha em runs/selfplay/resultados.csv, para o resultado não se perder no terminal."""
    path = os.path.normpath(RESULTS)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    limit = f"tc {args.tc}" if args.tc else (f"{args.nodes} nos" if args.nodes else f"{args.movetime} ms")
    if args.nodes_b or args.movetime_b:
        limit += f" / B: {args.nodes_b} nos" if args.nodes_b else f" / B: {args.movetime_b} ms"
    if errors:
        limit += f" ({errors} partidas descartadas por erro)"
    if interrupted:
        limit += " (interrompido)"
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["data", "motor_a", "motor_b", "opcoes_a", "opcoes_b", "limite", "partidas", "vitorias",
                        "empates", "derrotas", "pontos_pct", "elo", "elo_min", "elo_max", "perdas_tempo",
                        "segundos", "semente"])
        w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), name_a, name_b,
                    " ".join(args.opt_a or []), " ".join(args.opt_b or []), limit, wins + draws + losses,
                    wins, draws, losses, f"{100 * score:.1f}", round(elo), round(lo), round(hi),
                    timeouts if args.tc else "", round(seconds), args.seed])
    print(f"(resultado acrescentado em {path})")


if __name__ == "__main__":
    main()
