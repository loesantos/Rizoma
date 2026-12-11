#!/usr/bin/env python3
"""Verifica a opção MultiPV do Rizoma.

    python tests/check_multipv.py [./rizoma]

- MultiPV=1: a saída não muda (sem o campo multipv).
- MultiPV=3: três variantes por profundidade, com primeiros lances distintos, em ordem de valor,
  e o bestmove é o primeiro lance da variante 1.
- Com menos lances legais que variantes pedidas, mostra só as que existem.
"""
import subprocess
import sys

ENGINE = sys.argv[1] if len(sys.argv) > 1 else "./rizoma"
FENS = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"]


def run(fen, multipv, depth):
    p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.stdin.write(f"uci\nsetoption name MultiPV value {multipv}\nisready\nposition fen {fen}\ngo depth {depth}\n")
    p.stdin.flush()
    out = []
    for line in p.stdout:
        out.append(line.strip())
        if line.startswith("bestmove"):
            break
    p.stdin.write("quit\n")
    p.stdin.flush()
    p.wait()
    return out


def score(parts):
    i = parts.index("score")
    v = int(parts[i + 2])
    return (100000 - abs(v)) * (1 if v > 0 else -1) if parts[i + 1] == "mate" else v


def main():
    ok = True
    for fen in FENS:
        single = run(fen, 1, 8)
        if any(" multipv " in l for l in single):
            print("FALHA: MultiPV=1 não deveria mostrar o campo multipv"); ok = False
        out = run(fen, 3, 8)
        best = out[-1].split()[1]
        last = [l.split() for l in out if l.startswith("info depth 8 ")]
        firsts = [p[p.index("pv") + 1] for p in last]
        scores = [score(p) for p in last]
        idx = [int(p[p.index("multipv") + 1]) for p in last]
        good = (idx == [1, 2, 3] and len(set(firsts)) == 3 and scores == sorted(scores, reverse=True)
                and firsts[0] == best)
        print(("ok   " if good else "FALHA"), fen.split()[0][:28], firsts, scores, best)
        ok &= good
    few = run("7k/8/6K1/8/8/8/8/R7 b - - 0 1", 3, 6)   # só há Rg8
    lines = [l for l in few if l.startswith("info depth 6 ")]
    good = len(lines) == 1 and few[-1] == "bestmove h8g8"
    print(("ok   " if good else "FALHA"), "posição com um único lance legal:", len(lines), "variante(s)")
    ok &= good
    print("tudo certo" if ok else "HÁ FALHAS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
