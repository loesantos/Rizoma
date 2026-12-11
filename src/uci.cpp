// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "uci.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <unistd.h>
#include <sstream>
#include <thread>
#include <vector>

#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "packed.h"
#include "search.h"
#include "strategist.h"
#include "hyper.h"
#include "tt.h"

namespace rizoma {

namespace {

std::mutex IoMutex;
std::thread Worker;
Position Pos;

// Pasta do executável (para achar rizoma.nnue mesmo quando a interface usa outra pasta de trabalho).
std::string exe_dir() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    std::string p(buf, size_t(n));
    size_t slash = p.rfind('/');
    return slash == std::string::npos ? "." : p.substr(0, slash);
}

bool file_exists(const std::string& p) { return access(p.c_str(), R_OK) == 0; }

std::string resolve_net(const std::string& name) {
    if (name.empty() || name == "none" || name[0] == '/' || file_exists(name)) return name;
    return exe_dir() + "/" + name;
}

void load_net(const std::string& name, bool verbose) {
    std::string err;
    const std::string path = resolve_net(name);
    if (nnue::load(path, err)) {
        if (verbose)
            sync_print("info string avaliacao: " +
                       std::string(nnue::enabled() ? "NNUE " + path + " (" + std::to_string(nnue::Net->hidden) +
                                                         " neuronios)"
                                                   : "classica"));
    } else {
        sync_print("info string ERRO ao carregar a rede: " + err + " (usando a avaliacao classica)");
        nnue::load("none", err);
    }
    Pos.refresh_accumulator();
}

void load_strategist(const std::string& name, bool verbose) {
    std::string err;
    const std::string path = resolve_net(name);
    if (strat::load(path, err)) {
        if (verbose)
            sync_print("info string estrategista: " +
                       (strat::enabled() ? path + " (" + strat::describe() + ")" : std::string("desligado")));
    } else {
        sync_print("info string ERRO ao carregar o estrategista: " + err);
        strat::load("none", err);
    }
}

void load_hyper(const std::string& name, bool verbose) {
    std::string err;
    const std::string path = resolve_net(name);
    if (hyper::load(path, err)) {
        if (verbose)
            sync_print("info string correcao do NNUE: " +
                       (hyper::enabled() ? path + " (" + hyper::describe() + ")" : std::string("desligada")));
    } else {
        sync_print("info string ERRO ao carregar a correcao do NNUE: " + err);
        hyper::load("none", err);
    }
}

// hyper <FEN>: avalia a posição dada com a camada de saída corrigida a partir da posição atual
// (a raiz). Mostra a avaliação do NNUE sem e com a correção, em centipeões, do ponto de vista
// de quem joga na posição dada. Serve para conferir o motor contra o PyTorch.
void cmd_hyper(Position root, const std::string& fen) {
    if (!hyper::enabled() || !nnue::enabled()) {
        sync_print("info string falta a rede NNUE ou o arquivo de correcao");
        return;
    }
    Position leaf;
    if (!leaf.set_fen(fen)) {
        sync_print("info string FEN invalida");
        return;
    }
    leaf.refresh_accumulator();
    const int base = nnue::evaluate(leaf.accumulator(), leaf.stm);
    static strat::Output out;
    bool have = false;
    if (hyper::needs_context()) {
        if (!strat::enabled()) {
            sync_print("info string esta correcao precisa do estrategista");
            return;
        }
        MoveList list;
        generate_legal(root, list);
        strat::evaluate(root, list, out);
        have = true;
    }
    std::string err;
    if (!hyper::apply(have ? out.features : nullptr, have ? out.n_features : 0, root.stm, err)) {
        sync_print("info string " + err);
        return;
    }
    const int corrected = nnue::evaluate(leaf.accumulator(), leaf.stm);
    const int scalar = nnue::evaluate_scalar(leaf.accumulator(), leaf.stm);
    hyper::clear();
    sync_print("nnue " + std::to_string(base) + " corrigida " + std::to_string(corrected) + " escalar " +
               std::to_string(scalar));
}

// Mostra o valor e a nota de cada lance segundo o estrategista (para conferir contra o PyTorch).
void cmd_strat(Position pos) {
    if (!strat::enabled()) {
        sync_print("info string nenhum estrategista carregado");
        return;
    }
    MoveList list;
    generate_legal(pos, list);
    static strat::Output out;
    auto t0 = std::chrono::steady_clock::now();
    strat::evaluate(pos, list, out);
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    char buf[200];
    std::snprintf(buf, sizeof(buf), "valor %.6f  (vitoria de quem joga %.1f%%)  tempo %.2f ms", out.value,
                  100.0 / (1.0 + std::exp(-double(out.value))), double(us) / 1000.0);
    sync_print(buf);
    std::vector<int> order(size_t(list.size));
    for (int i = 0; i < list.size; ++i) order[size_t(i)] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return out.logits[a] > out.logits[b]; });
    for (int i : order) {
        std::snprintf(buf, sizeof(buf), "%s %.6f %.4f", move_to_uci(list.moves[i]).c_str(), out.logits[i],
                      out.priors[i]);
        sync_print(buf);
    }
}

// Joga lances aleatórios e confere o acumulador incremental contra o recalculado do zero,
// e a saída vetorial (AVX2) contra a escalar. As posições iniciais têm muitos roques,
// promoções (inclusive com captura) e capturas en passant, os casos delicados da atualização.
void nnue_check(int plies) {
    if (!nnue::enabled()) {
        sync_print("info string nenhuma rede carregada");
        return;
    }
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1",
        "rnbqkbnr/pp1ppppp/8/2pP4/8/8/PPP1PPPP/RNBQKBNR w KQkq c6 0 3",
    };
    std::mt19937 rng(42);
    long long checks = 0, errors = 0, eval_errors = 0;
    auto verify = [&](const Position& p) {
        nnue::Accumulator fresh;
        nnue::refresh(fresh, p.board);
        ++checks;
        errors += !nnue::same(fresh, p.accumulator());
        eval_errors += nnue::evaluate(p.accumulator(), p.stm) != nnue::evaluate_scalar(p.accumulator(), p.stm);
    };
    // Todos os lances e todas as respostas a partir de cada posição (cobre en passant e roques).
    for (const char* f : fens) {
        Position p;
        p.set_fen(f);
        MoveList first;
        generate_legal(p, first);
        for (Move m : first) {
            p.make(m);
            verify(p);
            MoveList second;
            generate_legal(p, second);
            for (Move r : second) {
                p.make(r);
                verify(p);
                p.unmake(r);
                verify(p);
            }
            p.unmake(m);
            verify(p);
        }
    }
    for (int game = 0; game < 60; ++game) {
        Position p;
        p.set_fen(fens[game % 6]);
        std::vector<Move> played;
        for (int ply = 0; ply < plies; ++ply) {
            MoveList list;
            generate_legal(p, list);
            if (list.size == 0) break;
            Move m = list.moves[rng() % list.size];
            p.make(m);
            played.push_back(m);
            verify(p);
        }
        while (!played.empty()) {  // desfaz tudo e confere de novo
            p.unmake(played.back());
            played.pop_back();
            verify(p);
        }
    }
    sync_print("nnuecheck: " + std::to_string(checks) + " verificacoes, " + std::to_string(errors) +
               " erros de acumulador, " + std::to_string(eval_errors) + " erros entre AVX2 e escalar");
}

void stop_and_join() {
    StopSearch = true;
    if (Worker.joinable()) Worker.join();
}

Move parse_move(Position& pos, const std::string& str) {
    MoveList list;
    generate_legal(pos, list);
    for (Move m : list)
        if (move_to_uci(m) == str) return m;
    return NO_MOVE;
}

void cmd_position(std::istringstream& in) {
    std::string token, fen;
    in >> token;
    if (token == "startpos") {
        fen = Position::StartFEN;
        in >> token;  // "moves", se houver
    } else if (token == "fen") {
        while (in >> token && token != "moves") fen += token + ' ';
    } else {
        return;
    }
    Position p;
    if (!p.set_fen(fen)) {
        sync_print("info string FEN invalida: " + fen);
        return;
    }
    while (in >> token) {
        Move m = parse_move(p, token);
        if (m == NO_MOVE) {
            sync_print("info string lance invalido: " + token);
            break;
        }
        p.make(m);
    }
    Pos = p;
}

void cmd_perft(Position pos, int depth) {
    auto t0 = std::chrono::steady_clock::now();
    MoveList list;
    generate_legal(pos, list);
    U64 total = 0;
    for (Move m : list) {
        pos.make(m);
        U64 n = depth <= 1 ? 1 : perft(pos, depth - 1);
        pos.unmake(m);
        total += n;
        sync_print(move_to_uci(m) + ": " + std::to_string(n));
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    sync_print("\nNodes searched: " + std::to_string(total));
    sync_print("info string tempo " + std::to_string(ms) + " ms");
}

void cmd_go(std::istringstream& in) {
    SearchLimits lim;
    std::string token;
    while (in >> token) {
        if (token == "wtime") in >> lim.time[WHITE];
        else if (token == "btime") in >> lim.time[BLACK];
        else if (token == "winc") in >> lim.inc[WHITE];
        else if (token == "binc") in >> lim.inc[BLACK];
        else if (token == "movestogo") in >> lim.movestogo;
        else if (token == "movetime") in >> lim.movetime;
        else if (token == "depth") in >> lim.depth;
        else if (token == "nodes") in >> lim.nodes;
        else if (token == "infinite") lim.infinite = true;
        else if (token == "perft") {
            int d = 1;
            in >> d;
            cmd_perft(Pos, d);
            return;
        }
    }
    if (lim.depth < 1) lim.depth = 1;
    if (lim.depth > MAX_PLY - 1) lim.depth = MAX_PLY - 1;

    stop_and_join();
    StopSearch = false;
    Position copy = Pos;
    Worker = std::thread([copy, lim]() {
        SearchResult r = search(copy, lim, true);
        sync_print("bestmove " + move_to_uci(r.best));
    });
}

void cmd_bench(int depth) {
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "6k1/5pp1/7p/8/8/7P/5PP1/3R2K1 w - - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    };
    SearchLimits lim;
    lim.depth = depth;
    U64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* f : fens) {
        Position p;
        p.set_fen(f);
        TT.clear();
        clear_search_heuristics();
        StopSearch = false;
        SearchResult r = search(p, lim, false);
        total += r.nodes;
        sync_print(std::string(f) + " | bestmove " + move_to_uci(r.best) + " score " + std::to_string(r.score) +
                   " nodes " + std::to_string(r.nodes));
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    sync_print("Nodes: " + std::to_string(total));
    sync_print("Time (ms): " + std::to_string(ms));
    sync_print("NPS: " + std::to_string(ms > 0 ? total * 1000 / ms : total));
}

bool handle(const std::string& line) {
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "uci") {
        sync_print(std::string("id name ") + ENGINE_NAME);
        sync_print(std::string("id author ") + ENGINE_AUTHOR);
        sync_print("option name Hash type spin default 64 min 1 max 4096");
        sync_print("option name Threads type spin default 1 min 1 max 1");
        sync_print("option name EvalFile type string default rizoma.nnue");
        sync_print("option name StrategistFile type string default rizoma.strat");
        sync_print(std::string("option name Strategist type check default ") +
                   (Options.strat_order ? "true" : "false"));
        sync_print(std::string("option name StrategistLMR type check default ") +
                   (Options.strat_lmr ? "true" : "false"));
        sync_print(std::string("option name StrategistTime type check default ") +
                   (Options.strat_time ? "true" : "false"));
        sync_print("option name StrategistPly type spin default " + std::to_string(Options.strat_ply) +
                   " min 0 max 8");
        sync_print(std::string("option name SEE type check default ") + (Options.see ? "true" : "false"));
        sync_print(std::string("option name IIR type check default ") + (Options.iir ? "true" : "false"));
        sync_print(std::string("option name Improving type check default ") + (Options.improving ? "true" : "false"));
        sync_print(std::string("option name HistoryLMR type check default ") + (Options.hist_lmr ? "true" : "false"));
        sync_print(std::string("option name CounterMove type check default ") + (Options.countermove ? "true" : "false"));
        sync_print(std::string("option name QSearchTT type check default ") + (Options.qs_tt ? "true" : "false"));
        sync_print(std::string("option name Singular type check default ") + (Options.singular ? "true" : "false"));
        sync_print(std::string("option name ContHistory type check default ") + (Options.cont_hist ? "true" : "false"));
        sync_print(std::string("option name NullMoveEval type check default ") + (Options.null_eval ? "true" : "false"));
        sync_print(std::string("option name TTEval type check default ") + (Options.tt_eval ? "true" : "false"));
        sync_print("option name MultiPV type spin default 1 min 1 max 16");
        sync_print("option name HyperFile type string default rizoma.hyper");
        sync_print(std::string("option name StrategistNNUE type check default ") +
                   (Options.strat_nnue ? "true" : "false"));
        sync_print("uciok");
    } else if (cmd == "isready") {
        sync_print("readyok");
    } else if (cmd == "ucinewgame") {
        stop_and_join();
        TT.clear();
        clear_search_heuristics();
        Pos.set_fen(Position::StartFEN);
    } else if (cmd == "setoption") {
        std::string token, name, value;
        in >> token;  // "name"
        while (in >> token && token != "value") name += (name.empty() ? "" : " ") + token;
        std::getline(in, value);
        value.erase(0, value.find_first_not_of(' '));
        value.erase(value.find_last_not_of(" \r\n") + 1);
        if (name == "Hash" && !value.empty()) {
            stop_and_join();
            TT.resize(std::stoul(value));
        } else if (name == "EvalFile") {
            stop_and_join();
            load_net(value, true);
        } else if (name == "StrategistFile") {
            stop_and_join();
            load_strategist(value, true);
        } else if (name == "Strategist") {
            stop_and_join();
            Options.strat_order = value == "true";
        } else if (name == "StrategistLMR") {
            stop_and_join();
            Options.strat_lmr = value == "true";
        } else if (name == "StrategistTime") {
            stop_and_join();
            Options.strat_time = value == "true";
        } else if (name == "StrategistPly" && !value.empty()) {
            stop_and_join();
            Options.strat_ply = std::clamp(std::stoi(value), 0, 8);
        } else if (name == "HyperFile") {
            stop_and_join();
            load_hyper(value, true);
        } else if (name == "SEE") {
            stop_and_join();
            Options.see = value == "true";
        } else if (name == "IIR") {
            stop_and_join();
            Options.iir = value == "true";
        } else if (name == "Improving") {
            stop_and_join();
            Options.improving = value == "true";
        } else if (name == "HistoryLMR") {
            stop_and_join();
            Options.hist_lmr = value == "true";
        } else if (name == "CounterMove") {
            stop_and_join();
            Options.countermove = value == "true";
        } else if (name == "QSearchTT") {
            stop_and_join();
            Options.qs_tt = value == "true";
        } else if (name == "Singular") {
            stop_and_join();
            Options.singular = value == "true";
        } else if (name == "ContHistory") {
            stop_and_join();
            Options.cont_hist = value == "true";
        } else if (name == "NullMoveEval") {
            stop_and_join();
            Options.null_eval = value == "true";
        } else if (name == "TTEval") {
            stop_and_join();
            Options.tt_eval = value == "true";
        } else if (name == "MultiPV" && !value.empty()) {
            stop_and_join();
            Options.multipv = std::clamp(std::stoi(value), 1, 16);
        } else if (name == "StrategistNNUE") {
            stop_and_join();
            Options.strat_nnue = value == "true";
        }
    } else if (cmd == "position") {
        stop_and_join();
        cmd_position(in);
    } else if (cmd == "go") {
        cmd_go(in);
    } else if (cmd == "stop") {
        stop_and_join();
    } else if (cmd == "quit") {
        stop_and_join();
        return false;
    } else if (cmd == "d") {
        sync_print(Pos.pretty());
    } else if (cmd == "eval") {
        Position p = Pos;
        p.refresh_accumulator();
        sync_print("Avaliacao classica (lado que joga): " + std::to_string(classical_evaluate(p)) + " cp");
        if (nnue::enabled())
            sync_print("Avaliacao NNUE     (lado que joga): " + std::to_string(evaluate(p)) + " cp  [" +
                       nnue::loaded_path() + "]");
    } else if (cmd == "see") {  // see <lance> <limiar>: 1 se a troca rende pelo menos o limiar
        std::string mv;
        int th = 0;
        in >> mv >> th;
        const Move m = parse_move(Pos, mv);
        sync_print(m == NO_MOVE ? "lance invalido" : std::to_string(int(Pos.see_ge(m, th))));
    } else if (cmd == "strat") {
        cmd_strat(Pos);
    } else if (cmd == "hyper") {
        std::string fen, w;
        while (in >> w) fen += (fen.empty() ? "" : " ") + w;
        cmd_hyper(Pos, fen);
    } else if (cmd == "nnuecheck") {
        int n = 60;
        in >> n;
        nnue_check(n);
    } else if (cmd == "perft") {
        int d = 1;
        in >> d;
        cmd_perft(Pos, d);
    } else if (cmd == "bench") {
        int d = 9;
        in >> d;
        cmd_bench(d);
    } else if (!cmd.empty()) {
        sync_print("info string comando desconhecido: " + cmd);
    }
    return true;
}

}  // namespace

void sync_print(const std::string& line) {
    std::lock_guard<std::mutex> lock(IoMutex);
    std::cout << line << std::endl;  // endl força o envio imediato
}

void uci_loop(int argc, char** argv) {
    TT.resize(64);
    // Carrega rizoma.nnue da pasta do executável, se existir; senão, avaliação clássica.
    if (file_exists(exe_dir() + "/rizoma.nnue")) load_net("rizoma.nnue", false);
    if (file_exists(exe_dir() + "/rizoma.strat")) load_strategist("rizoma.strat", false);
    if (file_exists(exe_dir() + "/rizoma.hyper")) load_hyper("rizoma.hyper", false);
    Pos.set_fen(Position::StartFEN);

    if (argc > 1 && std::string(argv[1]) == "convert") {  // ./rizoma convert saida.bin < base.jsonl
        std::exit(convert_lichess(argc - 2, argv + 2));
    }
    if (argc > 1 && std::string(argv[1]) == "convertpv") {  // ./rizoma convertpv pares.bin < base.jsonl
        std::exit(convert_pv_pairs(argc - 2, argv + 2));
    }
    if (argc > 1) {  // modo de linha de comando: ./rizoma bench 9  |  ./rizoma perft 5
        std::string line;
        for (int i = 1; i < argc; ++i) line += std::string(argv[i]) + (i + 1 < argc ? " " : "");
        handle(line);
        stop_and_join();
        return;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!handle(line)) return;
    }
    stop_and_join();
}

}  // namespace rizoma
