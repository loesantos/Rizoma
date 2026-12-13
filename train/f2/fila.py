"""Experiment queue for phase F2: runs a list of training runs in sequence, unattended.

Usage (from the repository root, with the Python environment activated):
  python train/f2/fila.py data/f2.bin                # original F2 queue (mask, layouts, seeds, 1500 TFLOP)
  python train/f2/fila.py data/f2.bin colisao        # collision extensions
  python train/f2/fila.py data/f2.bin referencias    # streaming ablations and external baselines
  python train/f2/fila.py data/f2.bin referencias2   # baselines at 1500 TFLOP, second seed of the ablations
  python train/f2/fila.py data/f2.bin hibrido        # SASASA with the dynamic bias in its attention blocks
  python train/f2/fila.py data/f2.bin 4500           # third budget, in several sessions
  python train/f2/fila.py data/f2.bin xadrez         # CNNs with the chess kernels of Goudet et al. (two seeds)

Each run appends to runs/f2/resultados.csv; progress goes to runs/f2/fila.log. Failed runs are
logged and skipped, finished runs are skipped, and Ctrl+C saves the progress of the current run,
so the same command resumes the queue.

(Em português:)
Fila de experimentos da F2: roda uma lista de treinos em sequência, sem acompanhamento.

Uso (na pasta Rizoma, com o .venv ativado):
  python train/f2/fila.py data/f2.bin            # fila original da F2
  python train/f2/fila.py data/f2.bin colisao    # extensões da colisão (dezembro de 2026)
  python train/f2/fila.py data/f2.bin referencias  # ablações do escoamento e referências externas
  python train/f2/fila.py data/f2.bin referencias2 # referências a 1500 TFLOP e 2.ª semente das ablações
  python train/f2/fila.py data/f2.bin hibrido      # SASASA com viés dinâmico nos blocos de atenção
  python train/f2/fila.py data/f2.bin 4500         # terceiro orçamento, em várias sessões
  python train/f2/fila.py data/f2.bin xadrez       # CNNs com os filtros enxadrísticos de Goudet et al.

- Cada experimento grava seu resultado em runs/f2/resultados.csv, como sempre.
- O andamento vai para runs/f2/fila.log (início, fim, duração, falhas).
- Se um experimento falhar, a fila registra e segue para o próximo.
- Experimentos já concluídos (o arquivo .pt existe) são pulados: dá para interromper
  com Ctrl+C e rodar o mesmo comando depois, que a fila continua de onde parou.
- O último experimento usa a proporção de blocos (layout) de maior acerto médio nos testes
  de 300 TFLOP com máscara; empates de até 0,5 ponto vão para a proporção mais rápida.
- Um experimento interrompido no meio retoma do último progresso salvo (a cada 10 min, e também
  no Ctrl+C, que salva antes de sair).

Duração estimada na MX130: umas 7 horas (fila f2), umas 5 horas (colisao) ou umas 4 horas (referencias).

Fila "colisao": testa, com máscara e layout SASASA a 300 TFLOP, três extensões da colisão do
escoamento, cada uma sozinha e em duas sementes. A referência são as duas execuções do SASASA
já feitas (38,34% e 38,56%), que a fila não repete.

Fila "referencias" (para o artigo): com máscara a 300 TFLOP, uma semente cada,
  - ablações do escoamento no SASASA: sem porta (nada bloqueia), só linhas e colunas, sem cavalos;
  - referências externas: transformer com viés de atenção dinâmico (como smolgen/GAB), torre
    convolucional no estilo AlphaZero e transformer com mapas de ataque exatos na entrada.
As referências internas (SASASA e transformer com máscara) já têm duas sementes cada.

Fila "referencias2" (umas 7 horas): a torre convolucional e o transformer com viés dinâmico a
1500 TFLOP (a vantagem do escoamento se mantém com mais computação?) e a segunda semente das três
ablações. Os treinos longos vêm primeiro, por serem a pergunta mais importante.

Fila "hibrido" (umas 6 horas): o SASASA com o viés de atenção dinâmico nos três blocos de atenção,
a 300 TFLOP (duas sementes) e a 1500 TFLOP. Responde se escoamento e viés dinâmico se somam.

Fila "4500" (umas 19 horas: ~11 h do escoamento e ~8 h do transformer com viés dinâmico): o terceiro
orçamento, para ver se as curvas da Figura 1 se cruzam. Pensada para rodar aos poucos: Ctrl+C de
manhã salva o progresso, e o mesmo comando à noite continua do mesmo ponto.
"""
import csv
import datetime
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "runs/f2"

# (nome, opções). "MELHOR" no layout é resolvido na hora, a partir dos resultados.
FILA = [
    # Repetição da comparação principal com a máscara de lances, em duas sementes
    ("transformer_mascara", ["--budget", "300", "--mask"]),
    ("escoamento_SASASA_mascara", ["--budget", "300", "--mask", "--layout", "SASASA"]),
    ("transformer_mascara_s2", ["--budget", "300", "--mask", "--seed", "2"]),
    ("escoamento_SASASA_mascara_s2", ["--budget", "300", "--mask", "--layout", "SASASA", "--seed", "2"]),
    # Proporção de blocos: mais escoamento, e só escoamento
    ("escoamento_SSASSA_mascara", ["--budget", "300", "--mask", "--layout", "SSASSA"]),
    ("escoamento_SSSSSS_mascara", ["--budget", "300", "--mask", "--layout", "SSSSSS"]),
    # Treino longo com a melhor proporção
    ("escoamento_melhor_mascara_1500", ["--budget", "1500", "--mask", "--layout", "MELHOR"]),
]
FILA_COLISAO = []
for semente in ("1", "2"):
    for opcao in ("opostos", "reflexao", "propria"):
        nome = f"colisao_{opcao}_SASASA_mascara" + ("" if semente == "1" else "_s2")
        FILA_COLISAO.append((nome, ["--budget", "300", "--mask", "--layout", "SASASA",
                                    "--collision", opcao, "--seed", semente]))

FILA_REFERENCIAS = [
    ("ablacao_sem_porta_SASASA_mascara", ["--layout", "SASASA", "--stream-variant", "sem_porta"]),
    ("ablacao_ortogonal_SASASA_mascara", ["--layout", "SASASA", "--stream-variant", "ortogonal"]),
    ("ablacao_sem_cavalo_SASASA_mascara", ["--layout", "SASASA", "--stream-variant", "sem_cavalo"]),
    ("ref_transformer_viesdinamico_mascara", ["--attn-bias", "dinamico"]),
    ("ref_resnet_mascara", ["--trunk", "resnet"]),
    ("ref_transformer_ataques_mascara", ["--attack-maps"]),
]
FILA_REFERENCIAS = [(nome, ["--budget", "300", "--mask", "--seed", "1"] + opts) for nome, opts in FILA_REFERENCIAS]

FILA_REFERENCIAS2 = [
    ("ref_resnet_mascara_1500", ["--budget", "1500", "--mask", "--seed", "1", "--trunk", "resnet"]),
    ("ref_transformer_viesdinamico_mascara_1500", ["--budget", "1500", "--mask", "--seed", "1",
                                                   "--attn-bias", "dinamico"]),
] + [(nome + "_s2", [o if o != "1" or opts[i - 1] != "--seed" else "2" for i, o in enumerate(opts)])
     for nome, opts in FILA_REFERENCIAS[:3]]

FILA_HIBRIDO = [
    ("hibrido_SASASA_viesdinamico_mascara", ["--budget", "300", "--mask", "--seed", "1", "--layout", "SASASA",
                                             "--attn-bias", "dinamico"]),
    ("hibrido_SASASA_viesdinamico_mascara_s2", ["--budget", "300", "--mask", "--seed", "2", "--layout", "SASASA",
                                                "--attn-bias", "dinamico"]),
    ("hibrido_SASASA_viesdinamico_mascara_1500", ["--budget", "1500", "--mask", "--seed", "1", "--layout", "SASASA",
                                                  "--attn-bias", "dinamico"]),
]

FILA_4500 = [
    ("escoamento_SASASA_mascara_4500", ["--budget", "4500", "--mask", "--seed", "1", "--layout", "SASASA"]),
    ("ref_transformer_viesdinamico_mascara_4500", ["--budget", "4500", "--mask", "--seed", "1",
                                                   "--attn-bias", "dinamico"]),
]

# Fila "xadrez" (umas 4 a 5 horas): as redes convolucionais com filtros enxadrísticos de Goudet,
# Joshi e Cazenave (CG 2024) e de Mathiot, Goudet e Cazenave (ICGA Journal, 2026), com máscara a
# 300 TFLOP, duas sementes. A torre residual tem os mesmos 4 blocos e 128 canais da referência
# convolucional; a MobileNet tem 8 blocos, para ficar com o mesmo número de parâmetros (1,2 M).
FILA_XADREZ = []
for semente in ("1", "2"):
    sufixo = "" if semente == "1" else "_s2"
    FILA_XADREZ += [
        ("ref_resnet_xadrez_mascara" + sufixo, ["--budget", "300", "--mask", "--seed", semente,
                                                "--trunk", "resnet_xadrez"]),
        ("ref_mobilenet_xadrez_mascara" + sufixo, ["--budget", "300", "--mask", "--seed", semente,
                                                   "--trunk", "mobilenet_xadrez", "--res-blocks", "8"]),
    ]

FILAS = {"f2": FILA, "colisao": FILA_COLISAO, "referencias": FILA_REFERENCIAS, "referencias2": FILA_REFERENCIAS2,
         "hibrido": FILA_HIBRIDO, "4500": FILA_4500,
         "xadrez": FILA_XADREZ}

CANDIDATOS = ["escoamento_SASASA_mascara", "escoamento_SSASSA_mascara", "escoamento_SSSSSS_mascara"]


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M} {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "fila.log"), "a") as f:
        f.write(line + "\n")


def melhor_layout():
    """Média do acerto por proporção de blocos (todas as sementes, 300 TFLOP, com máscara).
    Diferenças de até 0,5 ponto valem como empate (é a ordem da variação entre sementes);
    no empate, vence a proporção mais rápida."""
    path = os.path.join(OUT, "resultados.csv")
    stats = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                layout = row.get("layout") or ""
                if (row.get("mascara") == "sim" and layout in ("SASASA", "SSASSA", "SSSSSS")
                        and float(row["orcamento_TFLOP"]) == 300):
                    s = stats.setdefault(layout, [0.0, 0.0, 0])
                    s[0] += float(row["acerto_lance_pct"])
                    s[1] += float(row["minutos"])
                    s[2] += 1
    if not stats:
        return "SASASA", "sem resultados anteriores; usando SASASA"
    means = {k: (v[0] / v[2], v[1] / v[2], v[2]) for k, v in stats.items()}
    top = max(m[0] for m in means.values())
    tied = [k for k, m in means.items() if m[0] >= top - 0.5]
    best = min(tied, key=lambda k: means[k][1])
    desc = "; ".join(f"{k}: {m[0]:.2f}% em {m[1]:.0f} min ({m[2]} execução(ões))" for k, m in sorted(means.items()))
    return best, desc


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    data = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "f2"
    if which not in FILAS:
        print(f"fila desconhecida: {which} (opções: {', '.join(FILAS)})")
        sys.exit(1)
    fila = FILAS[which]
    os.makedirs(OUT, exist_ok=True)
    log(f"fila {which} iniciada: {len(fila)} experimentos")
    for name, opts in fila:
        if os.path.exists(os.path.join(OUT, f"{name}.pt")):
            log(f"pulado (já concluído): {name}")
            continue
        opts = list(opts)
        if "MELHOR" in opts:
            layout, desc = melhor_layout()
            opts[opts.index("MELHOR")] = layout
            log(f"proporções: {desc} -> escolhida: {layout}")
        cmd = [sys.executable, os.path.join(HERE, "train_f2.py"), data, "--name", name, "--out", OUT] + opts
        log(f"início: {name}  ({' '.join(opts)})")
        t0 = time.time()
        proc = subprocess.Popen(cmd)
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            # O Ctrl+C também chega ao treino, que salva o progresso e sai: espera por ele.
            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.kill()
            log(f"interrompida em {name} depois de {(time.time() - t0) / 60:.0f} min; "
                f"rode o mesmo comando para continuar")
            return
        minutes = (time.time() - t0) / 60
        if code == 0:
            log(f"fim: {name} em {minutes:.0f} min")
        else:
            log(f"FALHOU: {name} (código {code}) depois de {minutes:.0f} min; seguindo para o próximo")
    log("fila terminada")


if __name__ == "__main__":
    main()
