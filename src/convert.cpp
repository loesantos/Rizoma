// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Conversor da base de avaliações do Lichess (lichess_db_eval.jsonl) para o formato
// binário de treino. Uso típico:
//
//   zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convert data/lichess.bin
//
// Opções (depois do arquivo de saída):
//   --max N          para depois de guardar N posições
//   --min-depth D    descarta avaliações com profundidade menor que D (padrão 16)
//   --shards S       número de arquivos temporários usados para embaralhar (padrão 64)
//   --seed X         semente do embaralhamento
//   --keep-tactical  mantém posições em xeque e com melhor lance tático (para o estrategista da F2)
//
// Cada posição guarda também o melhor lance (primeiro lance da variante principal).
// Filtros: mates, posições em xeque, posições cujo melhor lance é captura ou promoção
// (avaliação estática de posições táticas ensina mal a rede) e posições impossíveis
// montadas à mão (mais de 32 peças, peões na primeira ou última fileira).

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "movegen.h"
#include "packed.h"

namespace rizoma {

namespace {

// ---------- JSON mínimo: só o necessário para uma linha da base ----------

struct JVal {
    enum Type { NUL, NUM, STR, ARR, OBJ, BOOL } type = NUL;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* get(const char* key) const {
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

struct JParser {
    const char* p;
    const char* end;
    bool ok = true;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool expect(char c) {
        ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        ok = false;
        return false;
    }
    std::string string_() {
        std::string s;
        if (!expect('"')) return s;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) ++p;
            s += *p++;
        }
        if (p < end) ++p;
        else ok = false;
        return s;
    }
    JVal value() {
        JVal v;
        ws();
        if (p >= end) {
            ok = false;
            return v;
        }
        if (*p == '{') {
            v.type = JVal::OBJ;
            ++p;
            ws();
            if (p < end && *p == '}') {
                ++p;
                return v;
            }
            while (ok) {
                std::string k = string_();
                if (!expect(':')) break;
                v.obj.emplace_back(std::move(k), value());
                ws();
                if (p < end && *p == ',') {
                    ++p;
                    continue;
                }
                expect('}');
                break;
            }
        } else if (*p == '[') {
            v.type = JVal::ARR;
            ++p;
            ws();
            if (p < end && *p == ']') {
                ++p;
                return v;
            }
            while (ok) {
                v.arr.push_back(value());
                ws();
                if (p < end && *p == ',') {
                    ++p;
                    continue;
                }
                expect(']');
                break;
            }
        } else if (*p == '"') {
            v.type = JVal::STR;
            v.str = string_();
        } else if (*p == 't' || *p == 'f' || *p == 'n') {
            v.type = *p == 'n' ? JVal::NUL : JVal::BOOL;
            while (p < end && std::isalpha(static_cast<unsigned char>(*p))) ++p;
        } else {
            v.type = JVal::NUM;
            char* e = nullptr;
            v.num = std::strtod(p, &e);
            if (e == p) ok = false;
            p = e;
        }
        return v;
    }
};

int material_white(const Position& pos) {
    static const int V[6] = {1, 3, 3, 5, 9, 0};
    int m = 0;
    for (int pt = PAWN; pt <= QUEEN; ++pt)
        m += V[pt] * (popcount(pos.pieces(WHITE, PieceType(pt))) - popcount(pos.pieces(BLACK, PieceType(pt))));
    return m;
}

// O lance vem em notação UCI do Chess960: o roque aparece como "rei captura a própria torre".
bool tactical_first_move(const Position& pos, const std::string& line) {
    if (line.size() < 4) return false;
    for (int i = 0; i < 4; ++i) {
        const char lo = i % 2 == 0 ? 'a' : '1', hi = i % 2 == 0 ? 'h' : '8';
        if (line[i] < lo || line[i] > hi) return false;
    }
    const int from = make_sq(line[0] - 'a', line[1] - '1');
    const int to = make_sq(line[2] - 'a', line[3] - '1');
    if (line.size() >= 5 && line[4] != ' ') return true;  // promoção
    const Piece moved = pos.board[from];
    const Piece target = pos.board[to];
    if (moved == NO_PIECE) return false;
    if (target != NO_PIECE) return color_of(target) != color_of(moved);  // captura (roque não conta)
    return type_of(moved) == PAWN && file_of(from) != file_of(to);       // en passant
}

// Converte o primeiro lance da variante (UCI do Chess960) num lance legal da posição.
Move find_move(Position& pos, const std::string& line) {
    if (line.size() < 4) return NO_MOVE;
    for (int i = 0; i < 4; ++i) {
        const char lo = i % 2 == 0 ? 'a' : '1', hi = i % 2 == 0 ? 'h' : '8';
        if (line[i] < lo || line[i] > hi) return NO_MOVE;
    }
    const int from = make_sq(line[0] - 'a', line[1] - '1');
    int to = make_sq(line[2] - 'a', line[3] - '1');
    // Roque no Chess960: rei "captura" a própria torre -> casa final do rei no xadrez normal.
    if (pos.board[from] != NO_PIECE && type_of(pos.board[from]) == KING && pos.board[to] != NO_PIECE &&
        color_of(pos.board[to]) == color_of(pos.board[from]))
        to = make_sq(file_of(to) > file_of(from) ? 6 : 2, rank_of(from));
    PieceType promo = NO_TYPE;
    if (line.size() >= 5) {
        switch (line[4]) {
            case 'n': promo = KNIGHT; break;
            case 'b': promo = BISHOP; break;
            case 'r': promo = ROOK; break;
            case 'q': promo = QUEEN; break;
            default: break;
        }
    }
    MoveList list;
    generate_legal(pos, list);
    for (Move m : list) {
        if (from_sq(m) != from || to_sq(m) != to) continue;
        if (move_type(m) == PROMOTION ? promo_type(m) == promo : promo == NO_TYPE) return m;
    }
    return NO_MOVE;
}

// Separa a variante principal em lances (texto UCI separado por espaços).
std::vector<std::string> split_line(const std::string& line) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) out.push_back(line.substr(i, j - i));
        i = j;
    }
    return out;
}

// Embaralha registros de tamanho fixo gravados em arquivos temporários e concatena na saída.
template <typename Rec>
bool shuffle_shards(const std::vector<std::string>& names, const std::string& out_path, std::mt19937_64& rng) {
    FILE* out = std::fopen(out_path.c_str(), "wb");
    if (!out) {
        std::cerr << "erro: nao consegui criar " << out_path << "\n";
        return false;
    }
    std::vector<Rec> buf;
    for (const std::string& name : names) {
        FILE* f = std::fopen(name.c_str(), "rb");
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f) / long(sizeof(Rec));
        std::fseek(f, 0, SEEK_SET);
        buf.resize(size_t(n));
        if (n > 0 && std::fread(buf.data(), sizeof(Rec), size_t(n), f) != size_t(n)) {
            std::cerr << "erro de leitura em " << name << "\n";
            return false;
        }
        std::fclose(f);
        std::shuffle(buf.begin(), buf.end(), rng);
        std::fwrite(buf.data(), sizeof(Rec), buf.size(), out);
        std::remove(name.c_str());
    }
    std::fclose(out);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------
// Pares para a F3: raiz + posição adiante na variante principal
// ---------------------------------------------------------------------------------------
//
//   zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convertpv data/f3_pares.bin --max 3000000
//
// Opções: --max N (pares), --min-depth D (padrão 20), --max-ply K (padrão 8),
//         --per-root P (padrão 3; com --min-lines, por variante), --min-lines L (padrão 1),
//         --shards S, --seed X.
// Com --min-lines 2 ou mais, usa as várias variantes (multi-PV) de cada posição, cada uma com
// a sua avaliação: posições adiante da mesma raiz com valores diferentes, o contraste de que a
// correção precisa para não achatar as diferenças entre lances.
// Ao longo da variante principal de uma busca profunda a avaliação não muda; a posição a k
// meios-lances recebe a avaliação da raiz, vista por quem joga nela. Só entram posições
// "quietas" (sem xeque e cujo próximo lance da variante não é captura nem promoção), que são
// as que a busca avalia estaticamente. Raízes com mate ou avaliação rasa ficam de fora.
int convert_pv_pairs(int argc, char** argv) {
    if (argc < 1) {
        std::cerr << "uso: zstd -dc lichess_db_eval.jsonl.zst | ./rizoma convertpv pares.bin "
                     "[--max N] [--min-depth D] [--max-ply K] [--per-root P] [--min-lines L] [--shards S] "
                     "[--seed X]\n";
        return 1;
    }
    const std::string out_path = argv[0];
    long long max_keep = -1;
    int min_depth = 20, max_ply = 8, per_root = 3, shards = 64, min_lines = 1;
    unsigned seed = 2026;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--max") max_keep = std::atoll(argv[++i]);
        else if (k == "--min-depth") min_depth = std::atoi(argv[++i]);
        else if (k == "--max-ply") max_ply = std::clamp(std::atoi(argv[++i]), 1, 30);
        else if (k == "--per-root") per_root = std::max(1, std::atoi(argv[++i]));
        else if (k == "--min-lines") min_lines = std::clamp(std::atoi(argv[++i]), 1, 8);
        else if (k == "--shards") shards = std::max(1, std::atoi(argv[++i]));
        else if (k == "--seed") seed = unsigned(std::atoi(argv[++i]));
    }

    std::vector<FILE*> tmp(shards);
    std::vector<std::string> tmp_names(shards);
    for (int i = 0; i < shards; ++i) {
        tmp_names[i] = out_path + ".tmp" + std::to_string(i);
        tmp[i] = std::fopen(tmp_names[i].c_str(), "wb");
        if (!tmp[i]) {
            std::cerr << "erro: nao consegui criar " << tmp_names[i] << "\n";
            return 1;
        }
    }
    std::mt19937_64 rng(seed);
    long long lines = 0, roots = 0, kept = 0, bad = 0, irregular = 0, mates = 0, shallow = 0, short_pv = 0,
              few_lines = 0;
    std::vector<long long> ply_hist(size_t(max_ply) + 1, 0);
    auto t0 = std::chrono::steady_clock::now();
    std::string line;
    Position pos;

    while (std::getline(std::cin, line)) {
        ++lines;
        if (max_keep >= 0 && kept >= max_keep) break;
        JParser jp{line.data(), line.data() + line.size()};
        JVal root = jp.value();
        const JVal* fen = root.get("fen");
        const JVal* evals = root.get("evals");
        if (!jp.ok || !fen || !evals || evals->type != JVal::ARR || !pos.set_fen(fen->str)) {
            ++bad;
            continue;
        }
        if (popcount(pos.occupied) > 32 || (pos.pieces(PAWN) & (RANK_1_BB | RANK_8_BB)) ||
            pos.attacked(pos.king_sq(~pos.stm), pos.stm)) {
            ++irregular;
            continue;
        }
        // Escolhe a avaliação: com --min-lines 1, a mais profunda; com mais, a que tiver mais
        // variantes (sem mate) entre as de profundidade suficiente, e depois a mais profunda.
        auto usable_lines = [](const JVal& e) {
            const JVal* p = e.get("pvs");
            int n = 0;
            if (p && p->type == JVal::ARR)
                for (const JVal& v : p->arr) n += v.get("cp") && v.get("line") && !v.get("mate");
            return n;
        };
        const JVal* best = nullptr;
        double best_depth = -1, best_knodes = -1;
        int best_lines = -1;
        for (const JVal& e : evals->arr) {
            const JVal* d = e.get("depth");
            const JVal* kn = e.get("knodes");
            const double dv = d ? d->num : 0, kv = kn ? kn->num : 0;
            const int nl = min_lines > 1 && dv >= min_depth ? usable_lines(e) : 0;
            if (nl > best_lines || (nl == best_lines && (dv > best_depth || (dv == best_depth && kv > best_knodes)))) {
                best = &e;
                best_depth = dv;
                best_knodes = kv;
                best_lines = nl;
            }
        }
        const JVal* pvs = best ? best->get("pvs") : nullptr;
        if (!pvs || pvs->type != JVal::ARR || pvs->arr.empty()) {
            ++bad;
            continue;
        }
        if (pvs->arr[0].get("mate")) {
            ++mates;
            continue;
        }
        if (!pvs->arr[0].get("cp") || !pvs->arr[0].get("line")) {
            ++bad;
            continue;
        }
        if (best_depth < min_depth) {
            ++shallow;
            continue;
        }
        if (min_lines > 1 && usable_lines(*best) < min_lines) {
            ++few_lines;
            continue;
        }
        const int root_cp_white = std::clamp(int(pvs->arr[0].get("cp")->num), -3000, 3000);
        const std::vector<std::string> first_line = split_line(pvs->arr[0].get("line")->str);
        Position tmp_pos = pos;
        const Move root_best = find_move(tmp_pos, first_line.empty() ? std::string() : first_line[0]);
        PackedPair pair;
        pair.root = pack(pos, pos.stm == WHITE ? root_cp_white : -root_cp_white, 255, int(best_depth), root_best);

        // Cada variante (só a primeira, com --min-lines 1) dá até per_root posições quietas, até
        // max_ply meios-lances adiante, com a avaliação daquela variante.
        const int n_lines = min_lines > 1 ? std::min<int>(int(pvs->arr.size()), 8) : 1;
        bool any = false;
        for (int li = 0; li < n_lines; ++li) {
            const JVal& pv = pvs->arr[size_t(li)];
            const JVal* cp = pv.get("cp");
            const JVal* pvline = pv.get("line");
            if (!cp || !pvline || pv.get("mate")) continue;
            const int cp_white = std::clamp(int(cp->num), -3000, 3000);
            const std::vector<std::string> moves = split_line(pvline->str);
            Position cur = pos;
            std::vector<std::pair<int, PackedPos>> cands;
            for (int k = 1; k <= max_ply && k < int(moves.size()); ++k) {
                const Move m = find_move(cur, moves[size_t(k - 1)]);
                if (m == NO_MOVE) break;
                cur.make(m);
                if (cur.in_check() || tactical_first_move(cur, moves[size_t(k)])) continue;
                const Move next = find_move(cur, moves[size_t(k)]);
                const int score = cur.stm == WHITE ? cp_white : -cp_white;
                PackedPos leaf = pack(cur, score, 255, int(best_depth), next);
                leaf.reserved = std::uint8_t(k | (li << 5));  // k nos 5 bits baixos, variante nos 3 altos
                cands.emplace_back(k, leaf);
            }
            std::shuffle(cands.begin(), cands.end(), rng);
            for (int i = 0; i < per_root && i < int(cands.size()); ++i) {
                pair.leaf = cands[size_t(i)].second;
                std::fwrite(&pair, sizeof(pair), 1, tmp[rng() % shards]);
                ++kept;
                ply_hist[size_t(cands[size_t(i)].first)]++;
                any = true;
            }
        }
        if (any) ++roots;
        else ++short_pv;
        if (lines % 200000 == 0) {
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cerr << "\r" << lines << " linhas lidas, " << kept << " pares (" << int(lines / std::max(secs, 1e-9))
                      << " linhas/s)   " << std::flush;
        }
    }
    for (FILE* f : tmp) std::fclose(f);
    std::cerr << "\nembaralhando...\n";
    if (!shuffle_shards<PackedPair>(tmp_names, out_path, rng)) return 1;

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "linhas lidas:  " << lines << "\n"
              << "raizes usadas: " << roots << "\n"
              << "pares:         " << kept << "  -> " << out_path << " (" << kept * 64 / (1024 * 1024) << " MB)\n"
              << "descartadas: mate " << mates << ", profundidade < " << min_depth << " " << shallow
              << ", menos de " << min_lines << " variantes " << few_lines << ", sem posicao quieta na variante "
              << short_pv << ", invalidas " << bad << ", irregulares " << irregular << "\n"
              << "pares por distancia (k = 1.." << max_ply << "):";
    for (int k = 1; k <= max_ply; ++k) std::cout << ' ' << ply_hist[size_t(k)];
    std::cout << "\ntempo: " << int(secs) << " s\n";
    return 0;
}

int convert_lichess(int argc, char** argv) {
    if (argc < 1) {
        std::cerr << "uso: zstd -dc lichess_db_eval.jsonl.zst | ./rizoma convert saida.bin "
                     "[--max N] [--min-depth D] [--shards S] [--seed X]\n";
        return 1;
    }
    const std::string out_path = argv[0];
    long long max_keep = -1;
    int min_depth = 16, shards = 64;
    unsigned seed = 2026;
    bool keep_tactical = false;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--keep-tactical") keep_tactical = true;
        else if (i + 1 >= argc) break;
        else if (k == "--max") max_keep = std::atoll(argv[++i]);
        else if (k == "--min-depth") min_depth = std::atoi(argv[++i]);
        else if (k == "--shards") shards = std::max(1, std::atoi(argv[++i]));
        else if (k == "--seed") seed = unsigned(std::atoi(argv[++i]));
    }

    // 1ª passada: cada posição vai para um arquivo temporário sorteado.
    std::vector<FILE*> tmp(shards);
    std::vector<std::string> tmp_names(shards);
    for (int i = 0; i < shards; ++i) {
        tmp_names[i] = out_path + ".tmp" + std::to_string(i);
        tmp[i] = std::fopen(tmp_names[i].c_str(), "wb");
        if (!tmp[i]) {
            std::cerr << "erro: nao consegui criar " << tmp_names[i] << "\n";
            return 1;
        }
    }
    std::mt19937_64 rng(seed);

    long long lines = 0, kept = 0, bad = 0, irregular = 0, no_move = 0, mates = 0, shallow = 0, checks = 0, tactical = 0;
    long long sign_total = 0, sign_agree = 0;
    std::vector<long long> depth_hist(8, 0);
    auto t0 = std::chrono::steady_clock::now();
    std::string line;
    Position pos;

    while (std::getline(std::cin, line)) {
        ++lines;
        if (max_keep >= 0 && kept >= max_keep) break;
        JParser jp{line.data(), line.data() + line.size()};
        JVal root = jp.value();
        const JVal* fen = root.get("fen");
        const JVal* evals = root.get("evals");
        if (!jp.ok || !fen || !evals || evals->type != JVal::ARR || !pos.set_fen(fen->str)) {
            ++bad;
            continue;
        }
        // Posições impossíveis no xadrez normal (montadas à mão no tabuleiro de análise):
        // mais de 32 peças, peões na primeira ou última fileira, ou o lado que não joga em xeque.
        if (popcount(pos.occupied) > 32 || (pos.pieces(PAWN) & (RANK_1_BB | RANK_8_BB)) ||
            pos.attacked(pos.king_sq(~pos.stm), pos.stm)) {
            ++irregular;
            continue;
        }

        // Avaliação de maior profundidade (desempate: mais nós).
        const JVal* best = nullptr;
        double best_depth = -1, best_knodes = -1;
        for (const JVal& e : evals->arr) {
            const JVal* d = e.get("depth");
            const JVal* kn = e.get("knodes");
            const double dv = d ? d->num : 0, kv = kn ? kn->num : 0;
            if (dv > best_depth || (dv == best_depth && kv > best_knodes)) {
                best = &e;
                best_depth = dv;
                best_knodes = kv;
            }
        }
        const JVal* pvs = best ? best->get("pvs") : nullptr;
        if (!pvs || pvs->type != JVal::ARR || pvs->arr.empty()) {
            ++bad;
            continue;
        }
        const JVal& pv = pvs->arr[0];
        if (pv.get("mate")) {
            ++mates;
            continue;
        }
        const JVal* cp = pv.get("cp");
        if (!cp) {
            ++bad;
            continue;
        }
        if (best_depth < min_depth) {
            ++shallow;
            continue;
        }
        if (!keep_tactical && pos.in_check()) {
            ++checks;
            continue;
        }
        const JVal* pvline = pv.get("line");
        if (!keep_tactical && pvline && tactical_first_move(pos, pvline->str)) {
            ++tactical;
            continue;
        }
        const Move best_move = pvline ? find_move(pos, pvline->str) : NO_MOVE;
        no_move += best_move == NO_MOVE;

        const int cp_white = std::clamp(int(cp->num), -3000, 3000);
        // Verificação do ponto de vista: com 3 peões ou mais de diferença material,
        // o sinal da avaliação deveria acompanhar o material (se cp for das brancas).
        const int mat = material_white(pos);
        if (std::abs(mat) >= 3 && cp_white != 0) {
            ++sign_total;
            sign_agree += (mat > 0) == (cp_white > 0);
        }
        const int score = pos.stm == WHITE ? cp_white : -cp_white;
        PackedPos pp = pack(pos, score, 255, int(best_depth), best_move);
        std::fwrite(&pp, sizeof(pp), 1, tmp[rng() % shards]);
        ++kept;
        depth_hist[std::min(7, int(best_depth) / 10)]++;

        if (lines % 1000000 == 0) {
            const double s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cerr << "\r" << lines / 1000000 << " milhoes de linhas lidas, " << kept << " guardadas ("
                      << int(lines / std::max(s, 1e-9)) << " linhas/s)   " << std::flush;
        }
    }
    for (FILE* f : tmp) std::fclose(f);
    std::cerr << "\nembaralhando...\n";

    // 2ª passada: embaralha cada arquivo temporário na memória e concatena.
    FILE* out = std::fopen(out_path.c_str(), "wb");
    if (!out) {
        std::cerr << "erro: nao consegui criar " << out_path << "\n";
        return 1;
    }
    std::vector<PackedPos> buf;
    for (int i = 0; i < shards; ++i) {
        FILE* f = std::fopen(tmp_names[i].c_str(), "rb");
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f) / long(sizeof(PackedPos));
        std::fseek(f, 0, SEEK_SET);
        buf.resize(size_t(n));
        if (n > 0 && std::fread(buf.data(), sizeof(PackedPos), size_t(n), f) != size_t(n)) {
            std::cerr << "erro de leitura em " << tmp_names[i] << "\n";
            return 1;
        }
        std::fclose(f);
        std::shuffle(buf.begin(), buf.end(), rng);
        std::fwrite(buf.data(), sizeof(PackedPos), buf.size(), out);
        std::remove(tmp_names[i].c_str());
    }
    std::fclose(out);

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "linhas lidas:            " << lines << "\n"
              << "posicoes guardadas:      " << kept << "  -> " << out_path << " ("
              << kept * 32 / (1024 * 1024) << " MB)\n"
              << "descartadas: mate " << mates << ", profundidade < " << min_depth << " " << shallow
              << ", xeque " << checks << ", lance tatico " << tactical << ", invalidas " << bad
              << ", irregulares " << irregular << "\n"
              << "posicoes sem melhor lance reconhecido: " << no_move
              << (keep_tactical ? "  (modo --keep-tactical: xeques e lances taticos mantidos)\n" : "\n")
              << "profundidades (0-9, 10-19, ..., 70+):";
    for (long long h : depth_hist) std::cout << ' ' << h;
    std::cout << "\n";
    if (sign_total > 0) {
        const double agree = 100.0 * double(sign_agree) / double(sign_total);
        std::cout << "verificacao do ponto de vista: em " << sign_total
                  << " posicoes com 3+ peoes de diferenca, o sinal de cp acompanha o material das brancas em "
                  << agree << "%";
        std::cout << (agree > 80 ? "  (OK: cp e do ponto de vista das brancas)\n"
                                 : "  (ATENCAO: cp parece NAO ser do ponto de vista das brancas)\n");
    }
    std::cout << "tempo: " << int(secs) << " s\n";
    return 0;
}

}  // namespace rizoma
