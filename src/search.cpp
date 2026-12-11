// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "search.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include <sstream>
#include <thread>

#include "eval.h"
#include "movegen.h"
#include "strategist.h"
#include "hyper.h"
#include "tt.h"
#include "uci.h"

namespace rizoma {

std::atomic<bool> StopSearch{false};
SearchOptions Options;

namespace {

using Clock = std::chrono::steady_clock;

Move Killers[MAX_PLY + 1][2];
int History[2][64][64];
Move CounterMoves[12][64];  // [peça que fez o lance anterior][casa de destino] -> refutação
// Histórico de continuação: [peça e destino do lance anterior][peça e destino deste lance]
int ContHist[12][64][12][64];
int Reductions[64][64];

// Cache das notas do estrategista nos nós abaixo da raiz, por chave Zobrist. Guarda a lista
// pseudo-legal na ordem em que generate() a produz (determinística), com as notas alinhadas.
// Sobrevive entre lances: a raiz do lance seguinte costuma estar na PV do anterior.
struct StratCacheEntry {
    U64 key = 0;
    int n = -1;
    Move moves[128];
    float logits[128];
};
constexpr int STRAT_CACHE_SIZE = 4096;
std::vector<StratCacheEntry> StratCache;
U64 StratEvals = 0;  // avaliações feitas fora da raiz (para a linha de informação)

struct Searcher {
    Position pos;
    SearchLimits limits;
    Clock::time_point start;
    long long soft_ms = 0, hard_ms = 0;
    bool timed = false;
    U64 nodes = 0;
    int root_depth = 0;
    int seldepth = 0;
    Move pv[MAX_PLY + 1][MAX_PLY + 1];
    int pv_len[MAX_PLY + 1];

    // Política do estrategista para os lances da raiz (vazia se não houver estrategista).
    MoveList root_moves;
    float root_prior[256];
    float root_logit[256];
    bool have_prior = false;

    // onpv[p]: o nó em p está no caminho mais à esquerda (o primeiro lance de cada nó desde a
    // raiz), que é a linha principal da iteração anterior quando a ordem vem da tabela.
    bool onpv[MAX_PLY + 2];
    int eval_stack[MAX_PLY + 4];   // avaliação estática por meio-lance (-VALUE_INF em xeque)
    Move move_stack[MAX_PLY + 4];  // lance que levou a cada meio-lance (NO_MOVE: raiz ou lance nulo)
    Move excluded[MAX_PLY + 4];    // lance excluído na busca de verificação da extensão singular
    // MultiPV: lances da raiz que já encabeçam uma variante desta iteração (ficam de fora das próximas)
    Move root_skip[256];
    int root_skip_n = 0;
    double strat_ms = 0.0;     // custo de uma avaliação, medido na raiz
    int strat_budget = 0;      // avaliações permitidas abaixo da raiz nesta busca
    int strat_used = 0;

    int root_index(Move m) const {
        for (int i = 0; i < root_moves.size; ++i)
            if (root_moves.moves[i] == m) return i;
        return -1;
    }

    long long elapsed() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    }

    void check_limits() {
        if (root_depth <= 1) return;  // a profundidade 1 sempre termina: sempre há um lance
        if ((timed && elapsed() >= hard_ms) || (limits.nodes && nodes >= limits.nodes)) StopSearch = true;
    }

    // `logit` não nulo: nota do estrategista para o lance; ela decide a ordem depois do lance
    // da tabela. Subpromoções ficam no fim (a política não distingue a peça da promoção).
    int score_move(Move m, Move tt_move, int ply, const float* logit = nullptr, Move counter = NO_MOVE,
                   bool use_see = true, const int* cont = nullptr) const {
        if (m == tt_move) return 1 << 30;
        if (logit) {
            if (move_type(m) == PROMOTION && promo_type(m) != QUEEN) return -(1 << 20);
            return (1 << 28) + int(*logit * 1000.0f);
        }
        if (pos.is_capture(m)) {
            const int victim = move_type(m) == EN_PASSANT ? PAWN : type_of(pos.board[to_sq(m)]);
            const int attacker = type_of(pos.board[from_sq(m)]);
            const int mvv = 100 * victim - attacker + (move_type(m) == PROMOTION ? 1000 : 0);
            // Capturas que perdem material na troca vão para depois dos lances silenciosos.
            if (use_see && Options.see && !pos.see_ge(m, 0)) return -(1 << 24) + mvv;
            return (1 << 28) + mvv;
        }
        if (move_type(m) == PROMOTION) return promo_type(m) == QUEEN ? (1 << 27) : -(1 << 20);
        if (m == Killers[ply][0]) return (1 << 26);
        if (m == Killers[ply][1]) return (1 << 26) - 1;
        if (m == counter) return (1 << 26) - 2;
        const int h = History[pos.stm][from_sq(m)][to_sq(m)];
        return cont ? h + cont[pos.board[from_sq(m)] * 64 + to_sq(m)] : h;
    }

    // Notas do estrategista para a lista pseudo-legal deste nó, ou nullptr se não for usá-lo aqui.
    float node_logit_buf[MAX_PLY + 1][256];
    strat::Output node_out;
    const float* node_logits(const MoveList& list, int ply, int depth, bool pv_node) {
        float* buf = node_logit_buf[ply];
        if (ply == 0) {
            if (!have_prior) return nullptr;
            for (int i = 0; i < list.size; ++i) {
                const int k = root_index(list.moves[i]);
                buf[i] = k < 0 ? -1e6f : root_logit[k];  // -1e6: lance ilegal, nunca é buscado
            }
            return buf;
        }
        if (!strat::enabled() || !pv_node || !onpv[ply] || ply > Options.strat_ply || depth < 4 || list.size < 2)
            return nullptr;
        StratCacheEntry& e = StratCache[pos.key & (STRAT_CACHE_SIZE - 1)];
        bool hit = e.key == pos.key && e.n == list.size;
        for (int i = 0; hit && i < list.size; ++i) hit = e.moves[i] == list.moves[i];
        if (hit) {
            std::copy(e.logits, e.logits + list.size, buf);
            return buf;
        }
        if (strat_used >= strat_budget) return nullptr;
        ++strat_used;
        strat::evaluate(pos, list, node_out);
        ++StratEvals;
        std::copy(node_out.logits, node_out.logits + list.size, buf);
        if (list.size <= 128) {
            e.key = pos.key;
            e.n = list.size;
            std::copy(list.moves, list.moves + list.size, e.moves);
            std::copy(buf, buf + list.size, e.logits);
        }
        return buf;
    }

    // Seleciona o próximo lance de maior nota (ordenação preguiçosa).
    static Move pick(MoveList& list, int* scores, int i) {
        int best = i;
        for (int j = i + 1; j < list.size; ++j)
            if (scores[j] > scores[best]) best = j;
        std::swap(list.moves[i], list.moves[best]);
        std::swap(scores[i], scores[best]);
        return list.moves[i];
    }

    void update_pv(int ply, Move m) {
        pv[ply][ply] = m;
        for (int i = ply + 1; i < pv_len[ply + 1]; ++i) pv[ply][i] = pv[ply + 1][i];
        pv_len[ply] = pv_len[ply + 1];
    }

    int qsearch(int alpha, int beta, int ply) {
        pv_len[ply] = ply;
        if ((++nodes & 1023) == 0) check_limits();
        if (StopSearch) return 0;
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAX_PLY - 1) return evaluate(pos);

        Move tt_move = NO_MOVE;
        if (Options.qs_tt) {  // só consulta: gravar aqui expulsaria entradas mais profundas
            bool found;
            const TTEntry* tte = TT.probe(pos.key, found);
            if (found) {
                tt_move = tte->move;
                const int s = score_from_tt(tte->score, ply);
                if (beta - alpha == 1 &&
                    (tte->bound == BOUND_EXACT || (tte->bound == BOUND_LOWER && s >= beta) ||
                     (tte->bound == BOUND_UPPER && s <= alpha)))
                    return s;
            }
        }

        const bool in_check = pos.in_check();
        int best = -VALUE_MATE + ply;
        int stand = 0;
        if (!in_check) {
            stand = evaluate(pos);
            if (stand >= beta) return stand;
            if (stand > alpha) alpha = stand;
            best = stand;
        }

        MoveList list;
        generate(pos, list, in_check ? GEN_ALL : GEN_CAPTURES);
        int scores[256];
        for (int i = 0; i < list.size; ++i)
            scores[i] = score_move(list.moves[i], tt_move, ply, nullptr, NO_MOVE, false);  // SEE só na poda

        const Color us = pos.stm;
        int legal = 0;
        for (int i = 0; i < list.size; ++i) {
            const Move m = pick(list, scores, i);
            // Poda delta: nem capturando a peça a avaliação alcança alfa.
            if (!in_check && move_type(m) != PROMOTION && pos.board[to_sq(m)] != NO_PIECE &&
                stand + PieceValueEg[type_of(pos.board[to_sq(m)])] + 200 < alpha)
                continue;
            // Capturas que perdem material na troca não mudam o resultado da busca de capturas.
            if (!in_check && Options.see && !pos.see_ge(m, 0)) continue;
            pos.make(m);
            if (pos.attacked(pos.king_sq(us), ~us)) {
                pos.unmake(m);
                continue;
            }
            ++legal;
            const int s = -qsearch(-beta, -alpha, ply + 1);
            pos.unmake(m);
            if (StopSearch) return 0;
            if (s > best) {
                best = s;
                if (s > alpha) {
                    alpha = s;
                    update_pv(ply, m);
                    if (s >= beta) break;
                }
            }
        }
        if (in_check && legal == 0) return -VALUE_MATE + ply;
        return best;
    }

    int negamax(int depth, int alpha, int beta, int ply, bool allow_null) {
        pv_len[ply] = ply;
        const bool pv_node = beta - alpha > 1;
        const bool root = ply == 0;

        if (!root) {
            if (pos.halfmove >= 100 || pos.is_repetition() || pos.insufficient_material()) return 0;
            // Poda pela distância do mate
            alpha = std::max(alpha, -VALUE_MATE + ply);
            beta = std::min(beta, VALUE_MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        const bool in_check = pos.in_check();
        if (in_check) ++depth;  // extensão de xeque
        if (depth <= 0) return qsearch(alpha, beta, ply);

        if ((++nodes & 1023) == 0) check_limits();
        if (StopSearch) return 0;
        if (ply >= MAX_PLY - 1) return evaluate(pos);

        const Move excl = excluded[ply];
        bool found;
        TTEntry* tte = TT.probe(pos.key, found);
        const Move tt_move = found ? tte->move : NO_MOVE;
        if (found && !pv_node && excl == NO_MOVE && tte->depth >= depth) {
            const int s = score_from_tt(tte->score, ply);
            if (tte->bound == BOUND_EXACT || (tte->bound == BOUND_LOWER && s >= beta) ||
                (tte->bound == BOUND_UPPER && s <= alpha))
                return s;
        }

        // Redução iterativa interna: sem lance da tabela, a ordem é pior; busca um nível a menos
        // (a próxima iteração já encontra o lance na tabela).
        if (Options.iir && depth >= 4 && tt_move == NO_MOVE && !in_check && excl == NO_MOVE) --depth;

        // Avaliação estática: reaproveitada da tabela quando foi calculada nesta mesma busca
        // (a correção do NNUE pelo estrategista pode mudar de uma busca para outra).
        int static_eval = -VALUE_INF;
        if (!in_check) {
            if (found && tte->eval != EVAL_NONE && tte->generation == TT.generation()) static_eval = tte->eval;
            else static_eval = evaluate(pos);
        }
        eval_stack[ply] = static_eval;
        // Avaliação usada nas podas: se a tabela tem um limite que a contradiz, fica com o limite.
        int prune_eval = static_eval;
        if (Options.tt_eval && found && !in_check && excl == NO_MOVE) {
            const int ts = score_from_tt(tte->score, ply);
            if (std::abs(ts) < VALUE_MATE_IN_MAX &&
                (tte->bound == BOUND_EXACT || (tte->bound == BOUND_LOWER && ts > static_eval) ||
                 (tte->bound == BOUND_UPPER && ts < static_eval)))
                prune_eval = ts;
        }
        // "Melhorando": a avaliação subiu em relação à da última vez que este lado jogou.
        bool improving = false;
        if (!in_check) {
            if (ply >= 2 && eval_stack[ply - 2] != -VALUE_INF) improving = static_eval > eval_stack[ply - 2];
            else if (ply >= 4 && eval_stack[ply - 4] != -VALUE_INF) improving = static_eval > eval_stack[ply - 4];
            else improving = true;
        }
        const bool imp_on = Options.improving;

        // Poda de futilidade reversa (margem menor quando a avaliação está melhorando)
        const int rfp_margin = 85 * (imp_on && improving ? depth - 1 : depth);
        if (!pv_node && !in_check && excl == NO_MOVE && depth <= 6 && std::abs(beta) < VALUE_MATE_IN_MAX &&
            prune_eval - rfp_margin >= beta)
            return prune_eval;

        // Lance nulo
        if (!pv_node && !in_check && excl == NO_MOVE && allow_null && depth >= 3 && prune_eval >= beta &&
            pos.has_non_pawn_material(pos.stm)) {
            const int R = 3 + depth / 4 + (Options.null_eval ? std::min((prune_eval - beta) / 200, 3) : 0);
            pos.make_null();
            onpv[ply + 1] = false;
            move_stack[ply + 1] = NO_MOVE;
            const int s = -negamax(depth - 1 - R, -beta, -beta + 1, ply + 1, false);
            pos.unmake_null();
            if (StopSearch) return 0;
            if (s >= beta) return s >= VALUE_MATE_IN_MAX ? beta : s;
        }

        // Extensão singular: se, sem o lance da tabela, nenhum outro chega perto do valor dele,
        // o lance é "único" e merece um nível a mais. Se até sem ele a busca passa de beta,
        // vários lances refutam a posição (corte múltiplo).
        int singular_ext = 0;
        if (Options.singular && !root && excl == NO_MOVE && depth >= 8 && found && tt_move != NO_MOVE &&
            tte->depth >= depth - 3 && (tte->bound == BOUND_LOWER || tte->bound == BOUND_EXACT) &&
            ply < 2 * root_depth) {
            const int tt_score = score_from_tt(tte->score, ply);
            if (std::abs(tt_score) < VALUE_MATE_IN_MAX) {
                const int sbeta = tt_score - 2 * depth;
                excluded[ply] = tt_move;
                const int v = negamax((depth - 1) / 2, sbeta - 1, sbeta, ply, false);
                excluded[ply] = NO_MOVE;
                if (StopSearch) return 0;
                if (v < sbeta) singular_ext = 1;
                else if (sbeta >= beta) return sbeta;
            }
        }

        MoveList list;
        generate(pos, list, GEN_ALL);
        int scores[256];
        const float* logits = Options.strat_order ? node_logits(list, ply, depth, pv_node) : nullptr;
        const Move prev = move_stack[ply];
        const Piece prev_piece = prev != NO_MOVE ? pos.board[to_sq(prev)] : NO_PIECE;
        const Move counter =
            Options.countermove && prev_piece != NO_PIECE ? CounterMoves[prev_piece][to_sq(prev)] : NO_MOVE;
        int* cont = Options.cont_hist && prev_piece != NO_PIECE ? &ContHist[prev_piece][to_sq(prev)][0][0] : nullptr;
        for (int i = 0; i < list.size; ++i)
            scores[i] = score_move(list.moves[i], tt_move, ply, logits ? &logits[i] : nullptr, counter, true, cont);
        const int lmp_count = imp_on && !improving ? (3 + 4 * depth) / 2 + 1 : 3 + 4 * depth;

        const Color us = pos.stm;
        const int orig_alpha = alpha;
        int best = -VALUE_INF, legal = 0;
        Move best_move = NO_MOVE;
        Move quiets_tried[256];
        Piece quiet_pieces[256];
        int n_quiets = 0;

        for (int i = 0; i < list.size; ++i) {
            const Move m = pick(list, scores, i);
            if (m == excl) continue;
            if (root && root_skip_n && std::find(root_skip, root_skip + root_skip_n, m) != root_skip + root_skip_n)
                continue;
            const bool quiet = !pos.is_capture(m) && move_type(m) != PROMOTION;
            const Piece moved = pos.board[from_sq(m)];
            // Troca estática, calculada antes do lance (a poda só acontece depois, sem xeque).
            const bool see_prune = Options.see && !root && !in_check && depth <= 6 && legal >= 1 &&
                                   best > -VALUE_MATE_IN_MAX &&
                                   !pos.see_ge(m, quiet ? -50 * depth : -100 * depth);

            pos.make(m);
            if (pos.attacked(pos.king_sq(us), ~us)) {
                pos.unmake(m);
                continue;
            }
            ++legal;
            const bool gives_check = pos.in_check();

            if (see_prune && !gives_check) {
                pos.unmake(m);
                continue;
            }

            // Podas de lances silenciosos em profundidade baixa
            if (!pv_node && !in_check && !gives_check && quiet && legal > 1 && best > -VALUE_MATE_IN_MAX) {
                if (depth <= 3 && legal > lmp_count) {
                    pos.unmake(m);
                    continue;
                }
                if (depth <= 2 && prune_eval + 120 * depth <= alpha) {
                    pos.unmake(m);
                    continue;
                }
            }
            if (quiet) quiets_tried[n_quiets] = m, quiet_pieces[n_quiets++] = moved;

            const int new_depth = depth - 1 + (m == tt_move ? singular_ext : 0);
            onpv[ply + 1] = onpv[ply] && legal == 1;
            move_stack[ply + 1] = m;
            int s;
            if (legal == 1) {
                s = -negamax(new_depth, -beta, -alpha, ply + 1, true);
            } else {
                int r = 0;
                if (depth >= 3 && legal > 3 && quiet && !in_check && !gives_check) {
                    r = Reductions[std::min(depth, 63)][std::min(legal, 63)];
                    if (pv_node) --r;
                    if (m == Killers[ply][0] || m == Killers[ply][1]) --r;
                    if (imp_on && !improving) ++r;
                    if (Options.hist_lmr) r -= History[us][from_sq(m)][to_sq(m)] / 8192;
                    if (root && have_prior && Options.strat_lmr) {
                        const int k = root_index(m);
                        const float p = k < 0 ? 0.0f : root_prior[k];
                        if (p >= 0.10f) --r;
                        else if (p < 0.01f) ++r;
                    }
                    r = std::clamp(r, 0, new_depth - 1);
                }
                s = -negamax(new_depth - r, -alpha - 1, -alpha, ply + 1, true);
                if (s > alpha && r > 0) s = -negamax(new_depth, -alpha - 1, -alpha, ply + 1, true);
                if (s > alpha && s < beta) s = -negamax(new_depth, -beta, -alpha, ply + 1, true);
            }
            pos.unmake(m);
            if (StopSearch) return 0;

            if (s > best) {
                best = s;
                best_move = m;
                if (s > alpha) {
                    alpha = s;
                    update_pv(ply, m);
                    if (s >= beta) {
                        if (quiet) {
                            if (Killers[ply][0] != m) {
                                Killers[ply][1] = Killers[ply][0];
                                Killers[ply][0] = m;
                            }
                            if (prev_piece != NO_PIECE) CounterMoves[prev_piece][to_sq(prev)] = m;
                            const int bonus = std::min(depth * depth, 400);
                            int& h = History[us][from_sq(m)][to_sq(m)];
                            h += bonus - h * bonus / 16384;
                            for (int q = 0; q < n_quiets - 1; ++q) {
                                int& hq = History[us][from_sq(quiets_tried[q])][to_sq(quiets_tried[q])];
                                hq -= bonus + hq * bonus / 16384;
                            }
                            if (cont) {
                                int& c = cont[moved * 64 + to_sq(m)];
                                c += bonus - c * bonus / 16384;
                                for (int q = 0; q < n_quiets - 1; ++q) {
                                    int& cq = cont[quiet_pieces[q] * 64 + to_sq(quiets_tried[q])];
                                    cq -= bonus + cq * bonus / 16384;
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }

        if (legal == 0) return excl != NO_MOVE ? alpha : in_check ? -VALUE_MATE + ply : 0;
        if (excl != NO_MOVE) return best;  // busca de verificação: não grava na tabela
        if (root && root_skip_n) return best;  // variante secundária: a raiz sem o melhor lance não vai à tabela

        const Bound bound = best >= beta ? BOUND_LOWER : best > orig_alpha ? BOUND_EXACT : BOUND_UPPER;
        TT.store(tte, pos.key, best_move, score_to_tt(best, ply), in_check ? EVAL_NONE : static_eval, depth, bound);
        return best;
    }

    void set_time() {
        const Color us = pos.stm;
        start = Clock::now();
        if (limits.movetime > 0) {
            timed = true;
            hard_ms = soft_ms = std::max(1, limits.movetime - 25);
        } else if (limits.time[us] >= 0 && !limits.infinite) {
            timed = true;
            const long long t = limits.time[us], inc = limits.inc[us];
            const long long mtg = limits.movestogo > 0 ? std::min(limits.movestogo, 40) : 30;
            const long long reserve = std::min(t / 10, 1000LL);
            soft_ms = std::max(1LL, (t - reserve) / mtg + inc * 3 / 4);
            hard_ms = std::max(1LL, std::min((t - reserve) / 3, soft_ms * 4));
            soft_ms = std::min(soft_ms, hard_ms);
        }
    }

    // Fator sobre o tempo planejado, conforme a busca concorde ou não com o estrategista.
    // Concordar só economiza tempo se o lance da busca estiver estável há duas iterações;
    // discordar de um lance que ele considera ruim pede verificação (pode ser tática ou ilusão).
    double guided_time_factor(Move best, Move strat_top, int stable) const {
        const int i = root_index(best);
        const float p_best = i < 0 ? 0.0f : root_prior[i];
        double f;
        if (best == strat_top) {
            f = p_best >= 0.5f ? 0.5 : p_best >= 0.25f ? 0.7 : 0.9;
            if (stable < 2) f = 1.0;
        } else {
            f = p_best < 0.05f ? 1.5 : 1.2;
        }
        return f;
    }

    std::string score_str(int s) const {
        if (s >= VALUE_MATE_IN_MAX) return "mate " + std::to_string((VALUE_MATE - s + 1) / 2);
        if (s <= -VALUE_MATE_IN_MAX) return "mate " + std::to_string(-(VALUE_MATE + s) / 2);
        return "cp " + std::to_string(s);
    }

    SearchResult run(bool print_info) {
        set_time();
        TT.new_search();
        std::memset(Killers, 0, sizeof(Killers));
        SearchResult result;

        // Garante um lance mesmo se a busca for interrompida muito cedo.
        MoveList legal;
        generate_legal(pos, legal);
        if (legal.size > 0) result.best = legal.moves[0];

        have_prior = false;
        onpv[0] = true;
        move_stack[0] = NO_MOVE;
        eval_stack[0] = -VALUE_INF;
        for (Move& e : excluded) e = NO_MOVE;
        strat_used = 0;
        strat_budget = 0;
        Move strat_top = NO_MOVE;
        const bool want_prior = Options.strat_order || Options.strat_lmr || Options.strat_time;
        const bool want_ctx = Options.strat_nnue && hyper::needs_context();
        static strat::Output out;  // a busca roda numa só linha de execução
        bool have_out = false;
        if (strat::enabled() && legal.size > 1 && (want_prior || want_ctx)) {
            const auto t_strat = Clock::now();
            strat::evaluate(pos, legal, out);
            have_out = true;
            strat_ms = std::max(0.05, std::chrono::duration<double, std::milli>(Clock::now() - t_strat).count());
        }
        if (have_out && want_prior) {
            // Abaixo da raiz, no máximo ~10% do tempo planejado (sem relógio: 4 por camada).
            strat_budget = timed ? int(0.10 * double(soft_ms) / strat_ms) : 4 * Options.strat_ply;
            root_moves = legal;
            std::copy(out.priors, out.priors + legal.size, root_prior);
            std::copy(out.logits, out.logits + legal.size, root_logit);
            have_prior = true;
            int top = 0;
            for (int i = 1; i < legal.size; ++i)
                if (out.priors[i] > out.priors[top]) top = i;
            result.best = legal.moves[top];  // se a busca for cortada cedo, vale o palpite dele
            strat_top = legal.moves[top];
            if (print_info) {
                char buf[200];
                std::snprintf(buf, sizeof(buf), "info string estrategista: %s (%.0f%%), vitoria %.0f%%, %lld ms",
                              move_to_uci(legal.moves[top]).c_str(), 100.0 * out.priors[top],
                              100.0 / (1.0 + std::exp(-double(out.value))), elapsed());
                sync_print(buf);
            }
        }

        // Passo 3 da F3: o estrategista reescreve a camada de saída do NNUE para esta busca.
        if (Options.strat_nnue && hyper::enabled() && (have_out || !hyper::needs_context())) {
            std::string err;
            if (!hyper::apply(have_out ? out.features : nullptr, have_out ? out.n_features : 0, pos.stm, err) &&
                print_info)
                sync_print("info string correcao do NNUE desligada: " + err);
        }

        // MultiPV: a cada profundidade, a variante k é buscada sem os lances que encabeçam 1..k-1.
        struct Line {
            int score = 0, len = 0;
            Move pv[MAX_PLY + 1];
        };
        const int n_lines = std::max(1, std::min(Options.multipv, legal.size));
        std::vector<Line> lines(n_lines);
        std::vector<int> prev_scores(n_lines, 0);
        root_skip_n = 0;

        int stable = 0;          // iterações seguidas com o mesmo melhor lance
        double time_factor = 1.0;
        // O tempo guiado só faz sentido com relógio (com tempo fixo por lance, soft = hard).
        const bool guided = have_prior && Options.strat_time && timed && limits.movetime <= 0;
        for (root_depth = 1; root_depth <= limits.depth && legal.size > 0; ++root_depth) {
            seldepth = 0;
            root_skip_n = 0;
            int s = 0, done = 0;
            for (int k = 0; k < n_lines; ++k) {
                int delta = 30, alpha = -VALUE_INF, beta = VALUE_INF;
                if (root_depth >= 5) {
                    alpha = std::max(prev_scores[k] - delta, -VALUE_INF);
                    beta = std::min(prev_scores[k] + delta, VALUE_INF);
                }
                while (true) {  // janela de aspiração
                    s = negamax(root_depth, alpha, beta, 0, true);
                    if (StopSearch) break;
                    if (s <= alpha) {
                        beta = (alpha + beta) / 2;
                        alpha = std::max(s - delta, -VALUE_INF);
                    } else if (s >= beta) {
                        beta = std::min(s + delta, VALUE_INF);
                    } else {
                        break;
                    }
                    delta += delta / 2 + 10;
                }
                if (StopSearch) break;
                if (pv_len[0] == 0) break;  // não deveria ocorrer: há pelo menos n_lines lances legais
                Line& line = lines[k];
                line.score = s;
                line.len = pv_len[0];
                std::copy(pv[0], pv[0] + pv_len[0], line.pv);
                prev_scores[k] = s;
                root_skip[root_skip_n++] = pv[0][0];
                ++done;
                if (k == 0) {
                    // A primeira variante é a busca completa: decide o lance, como sem MultiPV.
                    stable = (root_depth > 1 && pv[0][0] == result.best) ? stable + 1 : 0;
                    result.best = pv[0][0];
                    result.score = s;
                    result.depth = root_depth;
                }
            }
            root_skip_n = 0;
            if (done < n_lines) {
                // Interrompida: vale o resultado da última iteração completa (ou da 1.ª variante desta).
                if (root_depth == 1 && done == 0 && pv_len[0] > 0) result.best = pv[0][0];
                break;
            }

            // Variantes em ordem de valor: a busca de uma variante secundária pode superar a 1.ª
            // (instabilidade da busca); o lance escolhido é sempre o da primeira mostrada.
            std::vector<int> order(n_lines);
            for (int k = 0; k < n_lines; ++k) order[k] = k;
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return lines[a].score > lines[b].score; });
            if (order[0] != 0) {
                result.best = lines[order[0]].pv[0];
                result.score = lines[order[0]].score;
            }

            if (print_info) {
                const long long ms = elapsed();
                for (int r = 0; r < n_lines; ++r) {
                    const Line& line = lines[order[r]];
                    std::ostringstream o;
                    o << "info depth " << root_depth << " seldepth " << seldepth;
                    if (n_lines > 1) o << " multipv " << (r + 1);
                    o << " score " << score_str(line.score) << " nodes " << nodes << " nps "
                      << (ms > 0 ? nodes * 1000 / ms : nodes) << " time " << ms << " hashfull " << TT.hashfull()
                      << " pv";
                    for (int i = 0; i < line.len; ++i) o << ' ' << move_to_uci(line.pv[i]);
                    sync_print(o.str());
                }
            }
            s = lines[order[0]].score;

            if (guided && root_depth >= 4) time_factor = guided_time_factor(result.best, strat_top, stable);
            // não começa uma iteração que não termina
            if (timed && elapsed() >= (long long)(double(soft_ms) * time_factor * 0.6)) break;
            if (std::abs(s) >= VALUE_MATE_IN_MAX && root_depth > 8 && !limits.infinite) break;
        }
        result.nodes = nodes;
        if (print_info && Options.strat_ply > 0 && strat::enabled())
            sync_print("info string estrategista abaixo da raiz: " + std::to_string(StratEvals) + " avaliacoes");
        while (limits.infinite && !StopSearch) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        hyper::clear();
        return result;
    }
};

}  // namespace

void clear_search_heuristics() {
    std::memset(Killers, 0, sizeof(Killers));
    std::memset(History, 0, sizeof(History));
    for (auto& row : CounterMoves)
        for (Move& m : row) m = NO_MOVE;
    std::memset(ContHist, 0, sizeof(ContHist));
    for (auto& e : StratCache) e = StratCacheEntry();
}

SearchResult search(Position pos, const SearchLimits& limits, bool print_info) {
    static bool init = false;
    if (!init) {
        for (int d = 1; d < 64; ++d)
            for (int m = 1; m < 64; ++m) Reductions[d][m] = int(0.75 + std::log(d) * std::log(m) / 2.25);
        init = true;
    }
    if (StratCache.empty()) StratCache.resize(STRAT_CACHE_SIZE);
    StratEvals = 0;
    auto s = std::make_unique<Searcher>();
    s->pos = std::move(pos);
    s->pos.refresh_accumulator();
    s->limits = limits;
    return s->run(print_info);
}

}  // namespace rizoma
