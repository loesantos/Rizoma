// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Estrategista (fase F3): a rede da F2, com blocos de escoamento (propagação ao longo dos
// raios e saltos de cavalo, como no lattice Boltzmann) e blocos de atenção.
// Lê 64 fichas (uma por casa, vistas por quem joga) e devolve um valor (logit da vitória
// de quem joga) e uma nota (logit) para cada lance, usada para ordenar a busca na raiz.
// Inferência em float32, uma posição por vez; o formato vem de train/f2/export_f2.py.

#pragma once

#include <string>
#include <vector>

#include "movegen.h"

namespace rizoma::strat {

struct Output {
    float value = 0.0f;   // logit da probabilidade de vitória de quem joga
    float logits[256];    // nota de cada lance da lista recebida, na mesma ordem
    float priors[256];    // softmax das notas sobre os lances da lista
    float features[1024]; // contexto: média das casas na última camada (entrada da cabeça de valor)
    int n_features = 0;
};

bool load(const std::string& path, std::string& err);
bool enabled();
const std::string& loaded_path();
std::string describe();  // layout e tamanho, para mensagens

// Avalia a posição e dá nota aos lances de `moves` (que devem ser lances da posição).
void evaluate(const Position& pos, const MoveList& moves, Output& out);

}  // namespace rizoma::strat
