// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Correção da camada de saída do NNUE a partir da raiz (fase F3, hipótese H4).
// O estrategista resume a raiz num vetor de contexto c; uma rede pequena transforma c em
// pesos z, e a camada de saída da busca inteira passa a ser
//     w[p] = w_NNUE + dw[p] + sum_r z[p][r] U[p][r],   b[p] = b_NNUE + db[p] + z[p][R],
// com p = 0 nas posições em que joga o lado da raiz e p = 1 nas outras.
// Com posto R = 0 a correção é fixa (o controle do experimento: não olha a raiz).
// O arquivo (formato RZHY) vem de train/f3/train_f3.py.

#pragma once

#include <string>

#include "types.h"

namespace rizoma::hyper {

bool load(const std::string& path, std::string& err);
bool enabled();
bool needs_context();  // posto > 0
const std::string& loaded_path();
std::string describe();

// Calcula a camada de saída corrigida para uma raiz em que joga `root` e a liga no NNUE.
// `ctx` (n valores) é o contexto do estrategista; pode ser nulo se o posto for 0.
// Devolve false (e não liga nada) se o arquivo não combinar com a rede carregada.
bool apply(const float* ctx, int n, Color root, std::string& err);
void clear();  // volta à camada de saída original

}  // namespace rizoma::hyper
