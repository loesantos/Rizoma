// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Busca alfa-beta (PVS) com aprofundamento iterativo e quiescência.

#pragma once

#include <atomic>

#include "position.h"

namespace rizoma {

struct SearchLimits {
    int time[2] = {-1, -1};  // ms restantes para brancas e pretas
    int inc[2] = {0, 0};
    int movestogo = 0;
    int movetime = -1;
    int depth = MAX_PLY - 1;
    U64 nodes = 0;
    bool infinite = false;
};

struct SearchResult {
    Move best = NO_MOVE;
    int score = 0;
    int depth = 0;
    U64 nodes = 0;
};

extern std::atomic<bool> StopSearch;

// Uso do estrategista (F3) na raiz da busca; só vale se um estrategista estiver carregado.
struct SearchOptions {
    bool strat_order = true;  // ordena os lances da raiz pela política do estrategista
    bool strat_lmr = false;   // reduz menos os lances que ele prefere e mais os que ele descarta
    bool strat_time = false;  // com relógio: gasta menos quando busca e estrategista concordam,
                              // e mais quando a busca insiste num lance que ele descarta
    int strat_ply = 0;        // também ordena os nós PV até esta distância da raiz (0 = só a raiz)
    bool strat_nnue = false;  // aplica a correção da camada de saída do NNUE (arquivo HyperFile)

    // Técnicas clássicas de busca (cada uma pode ser desligada para medir sua contribuição)
    bool see = true;          // troca estática: ordena capturas ruins no fim e poda trocas perdedoras
    bool iir = true;          // redução iterativa interna: sem lance da tabela, busca um nível a menos
    bool improving = true;    // poda mais quando a avaliação piorou em relação a dois meios-lances atrás
    bool hist_lmr = true;     // o histórico do lance ajusta a redução tardia
    bool countermove = true;  // lance que refutou o lance anterior do adversário vem logo após os killers
    bool qs_tt = true;        // a busca de capturas consulta a tabela de transposição
    bool singular = true;     // estende o lance da tabela quando todos os outros são bem piores
    bool cont_hist = true;    // histórico de continuação: bom lance depois do lance anterior do adversário
    bool null_eval = true;    // o lance nulo reduz mais quanto mais a avaliação passa de beta
    bool tt_eval = true;      // o valor da tabela corrige a avaliação estática usada nas podas

    int multipv = 1;          // quantas variantes principais buscar e mostrar (análise)
};
extern SearchOptions Options;

void clear_search_heuristics();  // também esvazia o cache do estrategista
SearchResult search(Position pos, const SearchLimits& limits, bool print_info);

}  // namespace rizoma
