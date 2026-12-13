# Rizoma

*[English version: README.md](README.md)*

Motor de xadrez com redes neurais, de código aberto, feito para jogar bem num laptop.

O nome vem do rizoma de Deleuze e Guattari: uma estrutura em que qualquer ponto se
liga a qualquer outro. A ideia central do projeto é uma rede em que cada camada lê de
todas as anteriores, a informação se propaga pelo tabuleiro ao longo das linhas de
movimento das peças, e a rede decide quanto pensar em cada posição.

## Estado atual: F1 e F2 concluídas, F3 em andamento

- **Núcleo (F0):** bitboards com magic bitboards; gerador de lances validado por perft
  (20 posições de referência) e comparado com o python-chess; busca alfa-beta (PVS) com
  aprofundamento iterativo, janela de aspiração, quiescência, tabela de transposição,
  lance nulo, LMR, killers e histórico; protocolo UCI.
- **NNUE (F1):** rede 768 → 256 ou 512 (×2 perspectivas) → 1, com acumulador atualizado
  lance a lance e pesos inteiros. O motor carrega `rizoma.nnue` da própria pasta, se
  existir; senão usa a avaliação clássica. A primeira rede venceu a avaliação clássica por
  +37 =1 −2 e o Stockfish 16 com `UCI_Elo` 2600 por 82,5% dos pontos (200 ms por lance).
- **Dados e treino:** conversor da base de avaliações do Lichess e treinador em PyTorch.
- **Estrategista (F2):** modelos experimentais em `train/f2/` (ver seção própria). O vencedor,
  com blocos de escoamento e de atenção alternados (SASASA), acerta o melhor lance em 43%
  das posições de validação, contra 33% do transformer de mesmo custo.
- **Dois cérebros (F3):** o motor carrega `rizoma.strat` (o estrategista) da própria pasta e
  usa sua política para ordenar os lances da raiz (cerca de 3,5 ms por avaliação, com AVX2).

## Baixar e compilar

Requer git e g++ (ou clang++) com C++17.

```bash
git clone https://github.com/loesantos/Rizoma.git
cd Rizoma
g++ -std=c++17 -O3 -march=native -pthread src/*.cpp -o rizoma
```

O repositório já traz a rede de avaliação (`rizoma.nnue`) e o estrategista (`rizoma.strat`),
que o motor carrega da própria pasta. O executável fica otimizado para o processador desta
máquina; para levá-lo a outro computador, compile lá. Os dados e os modelos de treino não
estão no repositório; as seções de treino abaixo explicam como gerá-los.

## Jogar no PiChess

O [PiChess](https://github.com/loesantos/PiChess) é uma interface simples, no navegador,
para jogar contra o Rizoma, contra o [Conexo](https://github.com/loesantos/Conexo) (outro motor
do mesmo autor) ou ver os dois jogarem entre si. Ele detecta os motores sozinho quando as
pastas são vizinhas:

```bash
mkdir xadrez && cd xadrez
git clone https://github.com/loesantos/PiChess.git
git clone https://github.com/loesantos/Rizoma.git
git clone https://github.com/loesantos/Conexo.git
(cd Rizoma && g++ -std=c++17 -O3 -march=native -pthread src/*.cpp -o rizoma)
(cd Conexo && make -j4)
python3 PiChess/pichess.py
```

Em outra interface UCI, informe o caminho do executável `rizoma`.

Opções UCI: `Hash` (MB), `EvalFile` (arquivo da rede; `none` = avaliação clássica).

`MultiPV` (1 a 16, padrão 1) mostra as melhores variantes, cada uma numa linha
`info ... multipv k`: a cada profundidade, a variante k é buscada sem os lances que já
encabeçam as variantes anteriores. É o que a análise do PiChess usa. Com o padrão 1 a busca é
idêntica à de antes (mesmos nós e mesmo lance); com mais variantes, cada profundidade custa mais,
então não convém usá-la para jogar.

## Treinar a rede (fase F1)

Os comandos abaixo rodam dentro da pasta Rizoma. O treino usa o ambiente Python em
`.venv` com PyTorch 2.14 + CUDA 12.6 (a última versão com suporte pronto à MX130).

**1. Converter a base do Lichess** (`lichess_db_eval.jsonl.zst` em `data/`):

```bash
sudo apt install zstd          # se ainda não estiver instalado
zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convert data/lichess.bin --max 100000000
```

Cada posição ocupa 32 bytes: 100 milhões de posições dão 3,2 GB, e durante a conversão
é preciso outro tanto livre para os arquivos temporários do embaralhamento. Sem `--max`,
o conversor usa a base inteira. Outras opções: `--min-depth D` (padrão 16).
O relatório final confirma de que lado são as avaliações (deve dizer "OK").

Para testar o caminho todo antes da base real:
`python tests/make_fake_lichess.py 200000 > data/fake.jsonl` e
`./rizoma convert data/fake.bin < data/fake.jsonl`.

**2. Treinar:**

```bash
source .venv/bin/activate
python train/train.py data/lichess.bin --out runs/f1 --epochs 20 --epoch-size 20000000
```

A cada época o treinador mostra a perda e a velocidade, e grava `runs/f1/ultimo.pt`
e `runs/f1/rizoma.nnue`. Pode interromper com Ctrl+C e continuar com
`--resume runs/f1/ultimo.pt`. Sem GPU disponível, use `--device cpu`.
Para uma rede maior: `--hidden 512` ou `--hidden 768` (múltiplo de 32, até 1024; o motor lê o
tamanho do arquivo da rede).

**3. Conferir e usar a rede:**

```bash
python tests/check_nnue.py ./rizoma runs/f1/ultimo.pt   # motor e PyTorch devem concordar
python train/export.py runs/f1/ultimo.pt rizoma.nnue     # o motor passa a usar a rede
```

**4. Medir:**

```bash
# NNUE contra a avaliação clássica (o portão da F1)
python tests/selfplay.py ./rizoma ./rizoma --opt-b EvalFile=none --games 200 --movetime 100

# Contra o Stockfish limitado por Elo
python tests/selfplay.py ./rizoma /usr/games/stockfish --games 60 --movetime 200 \
    --opt-b UCI_LimitStrength=true --opt-b UCI_Elo=1800
```

## Fase F2: o estrategista Rizoma (experimentos)

Os modelos ficam em `train/f2/models.py`. Sem nenhuma opção, é um transformer de referência
(64 fichas, uma por casa); cada pilar do Rizoma pode ser ligado à parte:

| Opção | Pilar | Hipótese |
| --- | --- | --- |
| `--stream` | Propagação geométrica: populações que escoam pelos raios, bloqueadas pelas peças | H1 |
| `--dense` | Conexões rizomáticas: cada bloco lê uma mistura dinâmica dos anteriores | H2 |
| `--recurrent` | Núcleo recorrente, com o número de iterações T escolhido na avaliação | H3 |

Todos aprendem valor e política (o melhor lance). Para comparar com justiça, cada execução
recebe o mesmo orçamento de computação (`--budget`, em TFLOP de treino), não o mesmo número
de passos. Os resultados vão para `runs/f2/resultados.csv`.

```bash
# dados com o melhor lance de cada posição (inclui xeques e lances táticos)
zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convert data/f2.bin --keep-tactical --max 30000000

python train/f2/train_f2.py data/f2.bin --budget 300
python train/f2/train_f2.py data/f2.bin --budget 300 --stream
python train/f2/train_f2.py data/f2.bin --budget 300 --dense
python train/f2/train_f2.py data/f2.bin --budget 300 --recurrent --eval-T 2 4 8 16
python train/f2/train_f2.py data/f2.bin --budget 300 --stream --dense --recurrent --eval-T 2 4 8 16
```

Opções úteis: `--mask` restringe a política aos lances possíveis (pseudo-legais), no treino e
na avaliação; `--layout` define a sequência de blocos (`S` = escoamento, `A` = atenção, por
exemplo `SSASSA`); `--seed` muda a semente.

Para deixar uma série de experimentos rodando sozinha (umas 7 horas na MX130):

```bash
python train/f2/fila.py data/f2.bin
```

A fila registra o andamento em `runs/f2/fila.log`, segue em frente se um experimento falhar,
pula os já concluídos (dá para interromper e retomar) e escolhe sozinha, para o treino longo
do fim, a proporção de blocos que se saiu melhor nos testes curtos.

Extensões da colisão do escoamento (`--collision`, uma ou mais): `reflexao` (bounce-back
parcial, do Conexo: a fração bloqueada de um raio volta pela direção oposta; com 7 passos, só
ecos de peças a até 3 casas voltam a tempo), `opostos` (produto do que chega por direções
opostas, também do Conexo) e `propria` (cada raio multiplicado por uma projeção do conteúdo da
própria casa). Sem a opção, a rede é idêntica à de antes. A fila `colisao` testa as três, uma
por vez, em duas sementes (umas 5 horas):

```bash
python train/f2/fila.py data/f2.bin colisao
```

Redes com essas extensões ainda não podem ser exportadas para o motor.

Para o artigo, a fila `referencias` (umas 4 horas) mede o que cada ingrediente do escoamento
contribui e compara com referências externas, todas com máscara e 300 TFLOP:
`--stream-variant sem_porta | ortogonal | sem_cavalo` (sem bloqueio, só linhas e colunas, sem
cavalos), `--attn-bias dinamico` (transformer com viés de atenção gerado da posição, como o
smolgen/GAB), `--trunk resnet` (torre convolucional no estilo AlphaZero) e `--attack-maps`
(transformer que recebe os mapas de ataque exatos, ou seja, a geometria pronta).

```bash
python train/f2/fila.py data/f2.bin referencias
```

A fila `xadrez` treina redes convolucionais com os filtros enxadrísticos de Goudet, Joshi e
Cazenave (filtros 5×5 restritos aos lances de cavalo, torre ou bispo): `--trunk resnet_xadrez`
(a torre residual acima com esses filtros) e `--trunk mobilenet_xadrez --res-blocks 8` (blocos
MobileNet com os filtros na convolução em profundidade, como em Mathiot, Goudet e Cazenave),
duas sementes de cada. A MobileNet é lenta na MX130: umas 8 horas por treino.

```bash
python train/f2/fila.py data/f2.bin xadrez
```

`tests/test_stream.py` confere que a propagação geométrica reproduz exatamente as casas
atacadas por torres, bispos e damas; `tests/test_mask.py` confere a máscara de lances contra
o python-chess.

## Fase F3: o estrategista dentro do motor

O estrategista treinado na F2 roda em C++ (`src/strategist.*`, float32, uma posição por vez).
Para gerar o arquivo e conferir que o C++ dá o mesmo resultado que o PyTorch:

```bash
python train/f2/export_f2.py runs/f2/escoamento_melhor_mascara_1500.pt rizoma.strat
python tests/check_strategist.py runs/f2/escoamento_melhor_mascara_1500.pt
```

Opções UCI:

| Opção | Padrão | O que faz |
| --- | --- | --- |
| `StrategistFile` | `rizoma.strat` | Arquivo do estrategista (`none` desliga) |
| `Strategist` | `true` | Ordena os lances da raiz pela política do estrategista |
| `StrategistLMR` | `false` | Reduz menos, na raiz, os lances que ele prefere, e mais os que ele descarta |
| `StrategistTime` | `false` | Com relógio: pensa menos quando busca e estrategista concordam (com o lance estável), e mais quando a busca insiste num lance que ele descarta |
| `StrategistPly` | `0` | Também ordena os nós da linha principal até essa distância da raiz, com no máximo ~10% do tempo planejado |

```bash
# com e sem o estrategista, mesmo tempo por lance (o custo dele entra na conta)
python tests/selfplay.py ./rizoma ./rizoma --opt-b Strategist=false --movetime 200 --games 200

# contra o Stockfish com força total e nós fixos (limite próprio para o motor B)
python tests/selfplay.py ./rizoma <stockfish> --movetime 200 --nodes-b 20000 --games 200

# tempo guiado pelo estrategista: precisa de relógio (com tempo fixo por lance não há o que economizar)
python tests/selfplay.py ./rizoma ./rizoma --opt-a StrategistTime=true --tc 10+0.1 --games 200

# estrategista também nos nós da linha principal, até 3 meios-lances abaixo da raiz
python tests/selfplay.py ./rizoma ./rizoma --opt-a StrategistPly=3 --movetime 200 --games 200
```

Resultados até agora (200 partidas, tempo igual): ordenar a raiz pelo estrategista vale +30 Elo
(intervalo de 95%: −6 a +66).

### Passo 3: o estrategista corrige a saída do NNUE (hipótese H4)

A cada lance, o estrategista resume a raiz num vetor de contexto, e uma rede pequena transforma
esse contexto numa correção de posto baixo para os pesos de saída do NNUE. Essa camada
corrigida vale para todas as folhas daquela busca. Custa uma avaliação do estrategista por
lance; o acumulador do NNUE não muda. Há uma correção para as posições em que joga o lado da
raiz e outra para as do adversário.

Dados: ao longo da variante principal de uma busca profunda a avaliação não muda, então as
posições quietas de 1 a 8 meios-lances adiante recebem a avaliação da raiz.

Primeira tentativa (uma variante por raiz): o erro de validação caiu 14% com o contexto contra
4% da correção fixa, mas no jogo perdeu (−31 Elo contra a correção fixa). Como todas as
posições de uma raiz tinham o mesmo alvo, a correção aprendeu a puxar tudo para o valor da raiz
e achatou as diferenças entre lances (dispersão 0,74). Por isso os dados agora usam várias
variantes por posição (multi-PV), cada uma com sua avaliação, e a validação mede se a correção
ordena melhor as posições da mesma raiz.

```bash
# 1. pares com várias variantes por raiz
zstd -dc data/lichess_db_eval.jsonl.zst | ./rizoma convertpv data/f3_mpv.bin --min-lines 2 --per-root 2 --max 3000000

# 2. treina o controle (0), o deslocamento de nível (v) e a correção com contexto (8)
python train/f3/train_f3.py data/f3_mpv.bin --ranks 0,v,8

# 3. confere o motor contra o PyTorch
python tests/check_hyper.py data/f3_mpv.bin runs/f3/correcao_posto8.pt

# 4. match: com contexto contra a correção fixa
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 \
    --opt-a StrategistNNUE=true --opt-a HyperFile=runs/f3/rizoma_posto8.hyper \
    --opt-b StrategistNNUE=true --opt-b HyperFile=runs/f3/rizoma_posto0.hyper
```

| Opção | Padrão | O que faz |
| --- | --- | --- |
| `HyperFile` | `rizoma.hyper` | Arquivo da correção (`none` desliga) |
| `StrategistNNUE` | `false` | Aplica a correção em cada busca |

## Técnicas de busca (0.7 a 0.9)

Além de extensão de xeque, futilidade reversa, lance nulo, poda de lances tardios, futilidade e
redução tardia (LMR), que já existiam, a 0.7 acrescenta seis técnicas. Cada uma tem sua opção
UCI (todas ligadas por padrão), para medir a contribuição de cada uma desligando-a:

| Opção | O que faz |
| --- | --- |
| `SEE` | Troca estática: capturas que perdem material vão para o fim da ordem; trocas perdedoras são podadas na busca de capturas e em profundidade baixa |
| `IIR` | Redução iterativa interna: sem lance da tabela, busca um nível a menos |
| `Improving` | Poda mais quando a avaliação piorou em relação a dois meios-lances atrás |
| `HistoryLMR` | O histórico do lance ajusta a redução tardia |
| `CounterMove` | A refutação do lance anterior do adversário vem logo depois dos killers |
| `QSearchTT` | A busca de capturas consulta a tabela de transposição |
| `Singular` | (0.8) Estende o lance da tabela quando, sem ele, nenhum outro chega perto; corte múltiplo quando vários refutam |
| `ContHistory` | (0.8) Histórico de continuação: que lance costuma ser bom depois do lance anterior do adversário |
| `NullMoveEval` | (0.8) O lance nulo reduz mais quanto mais a avaliação passa de beta |
| `TTEval` | (0.9) Se a tabela tem um limite que contradiz a avaliação estática, as podas usam o limite |

Na 0.9 a tabela de transposição passou a ter grupos de 4 entradas por linha de cache (antes,
uma colisão apagava a entrada) e guarda a avaliação estática, que não é recalculada na mesma busca.
Como essas mudanças não têm opção, o teste é contra o executável anterior:

```bash
cp rizoma rizoma08            # antes de compilar a 0.9
g++ -std=c++17 -O3 -march=native -pthread src/*.cpp -o rizoma
python tests/selfplay.py ./rizoma ./rizoma08 --movetime 200 --games 200
```

```bash
# todas ligadas contra todas desligadas
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 \
    --opt-b SEE=false --opt-b IIR=false --opt-b Improving=false \
    --opt-b HistoryLMR=false --opt-b CounterMove=false --opt-b QSearchTT=false
# o lote da 0.8 (resultado da 0.7 contra tudo desligado: +65 Elo)
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 \
    --opt-b Singular=false --opt-b ContHistory=false --opt-b NullMoveEval=false
# contribuição de uma técnica: todas ligadas contra todas menos ela
python tests/selfplay.py ./rizoma ./rizoma --movetime 200 --games 200 --opt-b SEE=false
```

## Comandos extras do executável

| Comando | O que faz |
| --- | --- |
| `./rizoma bench 9` | Busca fixa em 8 posições; mostra nós e velocidade |
| `./rizoma perft 5` | Conta as posições até a profundidade dada |
| `./rizoma convert saida.bin` | Converte a base do Lichess (lida da entrada padrão) |
| `d` | Mostra o tabuleiro e a FEN |
| `eval` | Avaliação clássica e, se houver rede, a do NNUE |
| `nnuecheck` | Confere o acumulador incremental contra o recálculo do zero |
| `strat` | Valor e nota de cada lance segundo o estrategista |
| `see <lance> <limiar>` | 1 se a troca estática do lance rende pelo menos o limiar |
| `hyper <FEN>` | Avaliação NNUE da posição dada, sem e com a correção calculada a partir da posição atual |

## Testes

```bash
python tests/perft_test.py ./rizoma               # perft nas posições de referência
python tests/compare_python_chess.py ./rizoma     # posições aleatórias contra o python-chess
python tests/selfplay.py ./rizoma --games 10      # partidas completas, conferidas lance a lance
python tests/check_nnue.py ./rizoma runs/f1/ultimo.pt
python tests/test_stream.py                       # propagação geométrica = ataques reais
python tests/test_mask.py                         # máscara de lances = lances pseudo-legais
python tests/check_strategist.py runs/f2/escoamento_melhor_mascara_1500.pt  # C++ = PyTorch
python tests/check_multipv.py ./rizoma           # variantes distintas, em ordem, bestmove = variante 1
```

## Organização

| Arquivo | Conteúdo |
| --- | --- |
| `src/types.h`, `src/bitboard.*` | Tipos básicos, tabelas de ataque e magic bitboards |
| `src/position.*` | Tabuleiro, FEN, Zobrist, fazer/desfazer lances, acumulador do NNUE |
| `src/movegen.*` | Geração de lances e perft |
| `src/eval.*` | Avaliação clássica e escolha entre ela e o NNUE |
| `src/nnue.*` | Rede NNUE: carga do arquivo, acumulador, avaliação |
| `src/strategist.*` | Estrategista da F2 em C++: blocos de escoamento e de atenção |
| `src/hyper.*` | Correção da camada de saída do NNUE a partir da raiz (F3, passo 3) |
| `src/search.*`, `src/tt.*` | Busca e tabela de transposição |
| `src/packed.h`, `src/convert.cpp` | Formato binário de treino e conversor do Lichess |
| `src/uci.*` | Protocolo UCI e comandos extras |
| `train/` | Treinador do NNUE em PyTorch (`dataset.py`, `model.py`, `train.py`, `export.py`) |
| `train/f2/` | Estrategista da F2: dados, modelos e experimentos |
| `tests/` | Testes de perft, comparação com o python-chess, partidas e NNUE |

## Roteiro

| Fase | Conteúdo | Portão |
| --- | --- | --- |
| F0 | Núcleo clássico em C++ | perft correto, partidas sem erro (feito) |
| F1 | Tático NNUE treinado na GPU do laptop com as avaliações do Lichess | NNUE vence a avaliação clássica (feito) |
| F2 | Estrategista Rizoma em miniatura: propagação geométrica, conexões entre todas as camadas, núcleo recorrente | hipóteses H1 a H3 (feito: H1 confirmada) |
| F3 | Dois cérebros: o estrategista, na raiz, guia a busca do NNUE (primeiro passo: ordem dos lances) | hipótese H4 |
| F4 | Autojogo e refinamento | contínuo |

## Licença

GPL-3.0-or-later. Veja `LICENSE`.
