"""Modelos da fase F2: o estrategista Rizoma e o transformer de referência.

Todos recebem 64 fichas (uma por casa, já no referencial de quem joga) e produzem:
  valor   : logit da probabilidade de vitória de quem joga
  política: 4096 logits, um por par (origem, destino)

As três ideias do Rizoma podem ser ligadas e desligadas uma a uma, para as ablações:
  stream    (H1) propagação geométrica: populações que escoam ao longo das 8 direções de raio,
                 bloqueadas pelas peças (escoamento e colisão, como no lattice Boltzmann),
                 mais saltos de cavalo;
  dense     (H2) conexões rizomáticas: cada bloco lê uma mistura das saídas de todos os
                 anteriores, com pesos calculados casa a casa a partir do estado atual;
  recurrent (H3) núcleo recorrente: os mesmos blocos repetidos T vezes, relendo a entrada,
                 com T escolhido na hora (mais iterações = mais "pensamento").

Extensões da colisão do escoamento (testes de dezembro de 2026; as duas primeiras vêm do Conexo):
  reflexao  bounce-back parcial: a fração bloqueada de um raio volta pela direção oposta,
            com uma resposta de parede aprendida entre -0,85 e +0,85;
  opostos   produto, em cada casa, do que chega por direções opostas (N·S, L·O e diagonais):
            detecta casas entre dois fluxos colineares (cravadas, espetos, raios-X);
  propria   o que chega por cada raio multiplicado por uma projeção do conteúdo da própria
            casa ("o que eu vejo nesta direção × o que eu sou"), a qualquer distância.

Ablações do escoamento (--stream-variant):
  sem_porta   transmissão fixa em 1: nada bloqueia, cada raio soma tudo o que está na linha;
  ortogonal   só as 4 direções de torre (linhas e colunas), como nas varreduras da visão computacional;
  sem_cavalo  sem os saltos de cavalo na colisão.
Referências externas:
  attn_bias="dinamico"  transformer com viés de atenção gerado a partir da posição (como o
                        smolgen da Leela e o GAB do Chessformer), além do viés estático;
  trunk="resnet"        torre convolucional no estilo AlphaZero (convoluções 3x3 residuais);
  trunk="resnet_xadrez" a mesma torre com os filtros enxadrísticos de Goudet, Joshi e Cazenave
                        (CG 2024): convoluções 5x5 em que cada filtro só tem os 9 pesos do centro
                        e dos lances de uma peça a até duas casas (cavalo, torre ou bispo, um terço
                        dos canais para cada); a máscara é fixa, não depende da ocupação;
  trunk="mobilenet_xadrez"  blocos MobileNet (expansão 1x1, convolução em profundidade 5x5 com os
                        mesmos filtros enxadrísticos, projeção 1x1), a variante que deu o melhor
                        resultado em Mathiot, Goudet e Cazenave (ICGA Journal, 2026);
  attack_maps=True      a entrada recebe, em cada casa, quantas peças de cada tipo a atacam,
                        calculado de forma exata (raios param na primeira peça): a geometria
                        dada pronta, em vez de aprendida.
As cabeças de valor e de política são as mesmas em todos os modelos.
"""
import math

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

N_CODES = 13  # 12 peças + vazio

# Direções de raio (arquivo, fileira): 4 de torre e 4 de bispo; e os 8 saltos de cavalo.
RAY_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
KNIGHT_DIRS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
OPPOSITE = [RAY_DIRS.index((-df, -dr)) for df, dr in RAY_DIRS]          # direção oposta a cada uma
AXES = sorted({tuple(sorted((d, OPPOSITE[d]))) for d in range(len(RAY_DIRS))})  # 4 pares opostos
COLLISION_OPTIONS = ("reflexao", "opostos", "propria")
STREAM_VARIANTS = ("completo", "sem_porta", "ortogonal", "sem_cavalo")
ORTHOGONAL = [d for d, (df, dr) in enumerate(RAY_DIRS) if df == 0 or dr == 0]


def source_index(dirs):
    """idx[y, d] = casa de onde vem quem chega a y andando na direção d (64 = fora do tabuleiro)."""
    idx = torch.full((64, len(dirs)), 64, dtype=torch.long)
    for y in range(64):
        f, r = y % 8, y // 8
        for d, (df, dr) in enumerate(dirs):
            sf, sr = f - df, r - dr
            if 0 <= sf < 8 and 0 <= sr < 8:
                idx[y, d] = sr * 8 + sf
    return idx


def shift(x, idx):
    """x: (B, 64, D, c) -> valores vindos das casas vizinhas em cada direção (zero fora do tabuleiro)."""
    b, _, d, c = x.shape
    pad = torch.cat([x, x.new_zeros(b, 1, d, c)], dim=1)
    return pad[:, idx, torch.arange(d, device=x.device)]


class MLP(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, mult * dim), nn.GELU(), nn.Linear(mult * dim, dim))

    def forward(self, x):
        return self.net(x)


class DynamicBias(nn.Module):
    """Viés de atenção que depende da posição (à maneira do smolgen da Leela / GAB do Chessformer).

    Comprime cada casa em poucos canais, resume o tabuleiro inteiro num vetor e, para cada cabeça,
    gera um viés 64 x 64. A última camada (vetor -> 4096) é compartilhada por todos os blocos, como
    na Leela, para não multiplicar os parâmetros.
    """

    def __init__(self, dim, heads, generator, compress=16, hidden=128):
        super().__init__()
        self.heads, self.hidden = heads, hidden
        self.compress = nn.Linear(dim, compress, bias=False)
        self.summary = nn.Sequential(nn.Linear(64 * compress, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.per_head = nn.Sequential(nn.Linear(hidden, heads * hidden), nn.GELU())
        self.ln = nn.LayerNorm(hidden)
        self.generator = generator  # nn.Linear(hidden, 4096), compartilhada

    def forward(self, h):
        b = h.shape[0]
        z = self.summary(self.compress(h).flatten(1))                       # (B, hidden)
        z = self.ln(self.per_head(z).view(b, self.heads, self.hidden))      # (B, H, hidden)
        return self.generator(z).view(b, self.heads, 64, 64)


class AttentionBlock(nn.Module):
    """Bloco transformer padrão (pré-normalização), com viés de posição relativo aprendido."""

    def __init__(self, dim, heads, bias_generator=None):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = MLP(dim)
        # viés estático por par de casas (64 x 64) e por cabeça
        self.pos_bias = nn.Parameter(torch.zeros(heads, 64, 64))
        # viés dinâmico (opcional): gerado a partir da posição, como o smolgen/GAB
        self.dynamic = DynamicBias(dim, heads, bias_generator) if bias_generator is not None else None

    def forward(self, x):
        b, n, c = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.pos_bias[:, :n, :n].unsqueeze(0)
        if self.dynamic is not None:
            bias = bias + self.dynamic(h)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(y.transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(self.ln2(x))


class StreamBlock(nn.Module):
    """Pilar 1: escoamento e colisão.

    Cada casa injeta uma população em cada uma das 8 direções de raio e decide quanto do
    que chega por ela atravessa (transmissão entre 0 e 1, como uma parede parcial).
    Após `steps` passos, a população que chega a uma casa por uma direção reúne tudo o que
    a "enxerga" ao longo daquele raio, com os bloqueios aplicados. A colisão mistura, em cada
    casa, o que chegou pelas 8 direções e pelos 8 saltos de cavalo.
    """

    def __init__(self, dim, ray_ch=16, knight_ch=16, steps=7, collision=(), variant="completo"):
        super().__init__()
        bad = set(collision) - set(COLLISION_OPTIONS)
        if bad:
            raise ValueError(f"opções de colisão desconhecidas: {sorted(bad)}")
        if variant not in STREAM_VARIANTS:
            raise ValueError(f"variante de escoamento desconhecida: {variant}")
        if variant != "completo" and collision:
            raise ValueError("as extensões da colisão só valem para o escoamento completo")
        self.variant = variant
        self.n_dirs = 4 if variant == "ortogonal" else 8
        if variant == "sem_cavalo":
            knight_ch = 0
        self.steps, self.ray_ch, self.knight_ch = steps, ray_ch, knight_ch
        self.collision = tuple(c for c in COLLISION_OPTIONS if c in collision)
        self.ln = nn.LayerNorm(dim)
        nd = self.n_dirs
        self.inject = nn.Linear(dim, nd * ray_ch)
        self.gate = nn.Linear(dim, nd) if variant != "sem_porta" else None
        self.knight = nn.Linear(dim, 8 * knight_ch) if knight_ch else None
        n_in = nd * ray_ch + 8 * knight_ch
        if "reflexao" in self.collision:
            self.reflect = nn.Linear(dim, 8)
            nn.init.zeros_(self.reflect.weight)  # começa sem reflexão: igual ao escoamento puro
            nn.init.zeros_(self.reflect.bias)
        if "opostos" in self.collision:
            n_in += len(AXES) * ray_ch
        if "propria" in self.collision:
            self.own = nn.Linear(dim, 8 * ray_ch)
            n_in += 8 * ray_ch
        self.collide = nn.Sequential(nn.Linear(n_in, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        dirs = [RAY_DIRS[d] for d in ORTHOGONAL] if variant == "ortogonal" else RAY_DIRS
        self.register_buffer("ray_idx", source_index(dirs), persistent=False)
        self.register_buffer("knight_idx", source_index(KNIGHT_DIRS), persistent=False)
        self.register_buffer("opposite", torch.tensor(OPPOSITE), persistent=False)
        self.register_buffer("axis_a", torch.tensor([a for a, _ in AXES]), persistent=False)
        self.register_buffer("axis_b", torch.tensor([b for _, b in AXES]), persistent=False)
        if self.gate is not None:
            nn.init.constant_(self.gate.bias, 2.0)  # começa deixando passar (casas vazias transmitem)

    def propagate(self, inject, gate, reflect=None):
        """inject: (B,64,8,c); gate: (B,64,8,1). Devolve o que chega a cada casa por cada direção.

        reflect (B,64,8,1), opcional: coeficiente de bounce-back parcial. O que chega a uma casa
        pela direção oposta a d e é bloqueado ali (1 - transmissão) volta pela direção d, vezes a
        resposta de parede. Como transmissão + (1 - transmissão)·|resposta| < 1, nada cresce sem
        limite. Atenção ao alcance: o eco de uma peça a d casas leva 2d passos para voltar, então
        com 7 passos só chegam ecos de até 3 casas.
        """
        f = torch.zeros_like(inject)
        for _ in range(self.steps):
            f = shift(inject + gate * f, self.ray_idx)
            if reflect is not None:
                f = f + reflect * f[:, :, self.opposite]
        return f

    def forward(self, x):
        b = x.shape[0]
        h = self.ln(x)
        inject = self.inject(h).view(b, 64, self.n_dirs, self.ray_ch)
        if self.gate is not None:
            gate = torch.sigmoid(self.gate(h)).unsqueeze(-1)
        else:  # ablação: tudo atravessa, nada bloqueia
            gate = inject.new_ones(b, 64, self.n_dirs, 1)
        reflect = None
        if "reflexao" in self.collision:
            wall = 0.85 * torch.tanh(self.reflect(h)).unsqueeze(-1)            # (B,64,8,1)
            reflect = ((1 - gate) * wall)[:, :, self.opposite]                 # coeficiente por direção de saída
        rays = self.propagate(inject, gate, reflect)
        parts = [rays.flatten(2)]
        if self.knight is not None:
            parts.append(shift(self.knight(h).view(b, 64, 8, self.knight_ch), self.knight_idx).flatten(2))
        if "opostos" in self.collision:
            prod = rays[:, :, self.axis_a] * rays[:, :, self.axis_b]          # (B,64,4,c)
            parts.append((8 * torch.tanh(prod / 8)).flatten(2))                # limitado em ±8, suave
        if "propria" in self.collision:
            parts.append((rays * self.own(h).view(b, 64, 8, self.ray_ch)).flatten(2))
        return x + self.collide(torch.cat(parts, dim=-1))


class DenseMix(nn.Module):
    """Pilar 2: a entrada do bloco é uma mistura das últimas `window` saídas (e da entrada da rede),
    com pesos estáticos aprendidos mais uma parte dinâmica calculada casa a casa."""

    def __init__(self, dim, window):
        super().__init__()
        self.window = window
        self.static = nn.Parameter(torch.zeros(window + 1))
        with torch.no_grad():
            self.static[-1] = 1.0  # começa como a conexão residual comum (só o último estado)
        self.ln = nn.LayerNorm(dim)
        self.dynamic = nn.Linear(dim, window + 1)
        nn.init.zeros_(self.dynamic.weight)
        nn.init.zeros_(self.dynamic.bias)

    def forward(self, states):
        # states[0] = entrada da rede; depois as saídas dos blocos, da mais antiga à mais recente.
        # Soma termo a termo, sem empilhar os estados num tensor novo: a retropropagação só
        # guarda os pesos e as referências aos estados, que já existem (cabe na MX130).
        recent = states[1:][-self.window:]
        w = self.static + self.dynamic(self.ln(states[-1]))  # (B, 64, window+1)
        offset = self.window - len(recent)  # posições vazias da janela valem zero
        out = w[..., 0:1] * states[0]
        for k, s in enumerate(recent):
            j = offset + 1 + k
            out = out + w[..., j:j + 1] * s
        return out


class ResBlock(nn.Module):
    """Bloco residual do AlphaZero: conv 3x3 - BN - ReLU - conv 3x3 - BN, soma e ReLU."""

    def __init__(self, dim):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.b1, self.b2 = nn.BatchNorm2d(dim), nn.BatchNorm2d(dim)
        self.no_checkpoint = True  # BatchNorm e recomputação não combinam; a memória aqui é pequena

    def forward(self, x):  # x: (B, 64, dim), casas em ordem a1..h8
        b, n, c = x.shape
        y = x.transpose(1, 2).reshape(b, c, 8, 8)
        z = F.relu(self.b1(self.c1(y)))
        z = F.relu(self.b2(self.c2(z)) + y)
        return z.reshape(b, c, 64).transpose(1, 2)


def chess_kernel_masks(channels):
    """(channels, 1, 5, 5) máscaras 0/1: centro + 8 casas de cavalo, de torre (até 2 casas nas
    linhas e colunas) ou de bispo (até 2 casas nas diagonais), um terço dos canais para cada."""
    shapes = {
        "cavalo": [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)],
        "torre": [(d * s, 0) for d in (1, 2) for s in (1, -1)] + [(0, d * s) for d in (1, 2) for s in (1, -1)],
        "bispo": [(d * a, d * b) for d in (1, 2) for a in (1, -1) for b in (1, -1)],
    }
    masks = torch.zeros(channels, 1, 5, 5)
    kinds = list(shapes)
    for c in range(channels):
        kind = kinds[min(3 * c // channels, 2)]
        masks[c, 0, 2, 2] = 1
        for dr, df in shapes[kind]:
            masks[c, 0, 2 + dr, 2 + df] = 1
    return masks


class ChessConv(nn.Conv2d):
    """Convolução 5x5 cujos pesos fora da máscara enxadrística ficam em zero (a máscara é fixa)."""

    def __init__(self, cin, cout, groups=1):
        super().__init__(cin, cout, 5, padding=2, groups=groups, bias=False)
        self.register_buffer("mask", chess_kernel_masks(cout))

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, None, 1, 2, 1, self.groups)


class ChessResBlock(nn.Module):
    """Bloco residual com os filtros enxadrísticos 5x5 no lugar das convoluções 3x3."""

    def __init__(self, dim):
        super().__init__()
        self.c1, self.c2 = ChessConv(dim, dim), ChessConv(dim, dim)
        self.b1, self.b2 = nn.BatchNorm2d(dim), nn.BatchNorm2d(dim)
        self.no_checkpoint = True

    def forward(self, x):
        b, n, c = x.shape
        y = x.transpose(1, 2).reshape(b, c, 8, 8)
        z = F.relu(self.b1(self.c1(y)))
        z = F.relu(self.b2(self.c2(z)) + y)
        return z.reshape(b, c, 64).transpose(1, 2)


class ChessMobileBlock(nn.Module):
    """Bloco MobileNet invertido: 1x1 expande, 5x5 em profundidade com filtros enxadrísticos, 1x1 projeta."""

    def __init__(self, dim, expansion=4):
        super().__init__()
        hid = dim * expansion
        self.expand, self.b1 = nn.Conv2d(dim, hid, 1, bias=False), nn.BatchNorm2d(hid)
        self.depth, self.b2 = ChessConv(hid, hid, groups=hid), nn.BatchNorm2d(hid)
        self.project, self.b3 = nn.Conv2d(hid, dim, 1, bias=False), nn.BatchNorm2d(dim)
        # Com 512 canais expandidos, os intermediários de 8 blocos passam de 1,5 GB: este bloco aceita
        # recomputação na GPU de 2 GB. A recomputação atualiza as médias do BatchNorm duas vezes com o
        # mesmo lote, o que só equivale a um momento um pouco maior; o treino em si não muda.
        self.no_checkpoint = False

    def forward(self, x):
        b, n, c = x.shape
        y = x.transpose(1, 2).reshape(b, c, 8, 8)
        z = F.relu(self.b1(self.expand(y)))
        z = F.relu(self.b2(self.depth(z)))
        z = self.b3(self.project(z)) + y
        return z.reshape(b, c, 64).transpose(1, 2)


CONV_TRUNKS = ("resnet", "resnet_xadrez", "mobilenet_xadrez")


# Para os mapas de ataque: quais tipos de peça deslizam em cada direção (códigos de data.py:
# 0..5 = minhas P N B R Q K, 6..11 = do adversário; as minhas sobem o tabuleiro).
_SLIDES = torch.zeros(12, 8)
for _code in range(12):
    _kind = _code % 6
    for _d, (_df, _dr) in enumerate(RAY_DIRS):
        _orth = _df == 0 or _dr == 0
        if _kind == 4 or (_kind == 3 and _orth) or (_kind == 2 and not _orth):
            _SLIDES[_code, _d] = 1
_STEPS = torch.zeros(12, 8)            # um passo: rei em todas as direções; peões em diagonal
for _d, (_df, _dr) in enumerate(RAY_DIRS):
    _STEPS[5, _d] = _STEPS[11, _d] = 1
    if _df != 0 and _dr == 1:
        _STEPS[0, _d] = 1                # meus peões atacam para cima
    if _df != 0 and _dr == -1:
        _STEPS[6, _d] = 1                # os do adversário, para baixo


def attack_counts(boards):
    """(B,64) códigos -> (B,64,12): em cada casa, quantas peças de cada tipo a atacam.

    Exato e sem parâmetros: os raios de bispo, torre e dama param na primeira peça; cavalos,
    reis e peões atacam as casas de sempre. É o escoamento com portas fixas (transmite só por
    casas vazias) e injeção conhecida.
    """
    onehot = F.one_hot(boards, N_CODES).float()                          # (B,64,13)
    pieces, empty = onehot[..., :12], onehot[..., 12:]                   # (B,64,12), (B,64,1)
    ray_idx = source_index(RAY_DIRS).to(boards.device)
    knight_idx = source_index(KNIGHT_DIRS).to(boards.device)
    slides, steps = _SLIDES.to(boards.device), _STEPS.to(boards.device)
    inject = pieces.unsqueeze(2) * slides.t().unsqueeze(0).unsqueeze(0)   # (B,64,8,12)
    gate = empty.unsqueeze(2)                                            # (B,64,1,1)
    f = torch.zeros_like(inject)
    for _ in range(7):
        f = shift(inject + gate * f, ray_idx)
    total = f.sum(dim=2)
    total = total + shift(pieces.unsqueeze(2) * steps.t().unsqueeze(0).unsqueeze(0), ray_idx).sum(dim=2)
    knights = torch.zeros_like(pieces)
    knights[..., 1], knights[..., 7] = pieces[..., 1], pieces[..., 7]
    total = total + shift(knights.unsqueeze(2).expand(-1, -1, 8, -1).contiguous(), knight_idx).sum(dim=2)
    return total


class Rizoma(nn.Module):
    """Estrategista. Sem nenhum pilar ligado, é o transformer de referência."""

    def __init__(self, dim=128, heads=4, blocks=6, stream=False, dense=False, recurrent=False,
                 core_blocks=2, window=8, layout=None, collision=(), stream_variant="completo",
                 attn_bias="estatico", trunk="padrao", res_blocks=4, attack_maps=False):
        super().__init__()
        # layout: sequência de blocos, "S" = escoamento, "A" = atenção (ex.: "SSASSA").
        # Sem layout: com escoamento, alterna S e A; sem escoamento, só atenção.
        if layout:
            layout = layout.upper()
            if set(layout) - {"S", "A"}:
                raise ValueError("layout aceita só as letras S e A")
            stream = "S" in layout
            if not recurrent:
                blocks = len(layout)
        self.layout = layout
        self.collision = tuple(collision)
        self.stream_variant, self.attn_bias, self.trunk = stream_variant, attn_bias, trunk
        if attn_bias not in ("estatico", "dinamico"):
            raise ValueError("attn_bias: estatico ou dinamico")
        if trunk not in ("padrao",) + CONV_TRUNKS:
            raise ValueError("trunk: padrao, " + ", ".join(CONV_TRUNKS))
        if trunk in CONV_TRUNKS and (layout or stream or dense or recurrent):
            raise ValueError("a torre convolucional não se combina com escoamento, layout ou pilares")
        self.attack_maps = attack_maps
        self.attack_in = nn.Linear(12, dim) if attack_maps else None
        generator = nn.Linear(128, 64 * 64) if attn_bias == "dinamico" else None
        self.bias_generator = generator
        self.stream, self.dense, self.recurrent = stream, dense, recurrent
        self.checkpoint = False  # ligado pelo treinador quando a memória da GPU é curta
        self.embed = nn.Embedding(N_CODES, dim)
        self.pos = nn.Parameter(torch.randn(64, dim) * 0.02)

        def make_block(i):
            if layout:
                kind = layout[i % len(layout)]
            else:  # com propagação geométrica, os blocos alternam escoamento e atenção
                kind = "S" if stream and i % 2 == 0 else "A"
            if trunk == "resnet":
                return ResBlock(dim)
            if trunk == "resnet_xadrez":
                return ChessResBlock(dim)
            if trunk == "mobilenet_xadrez":
                return ChessMobileBlock(dim)
            if kind == "S":
                return StreamBlock(dim, collision=collision, variant=stream_variant)
            return AttentionBlock(dim, heads, generator)

        if recurrent:
            self.prelude = nn.ModuleList([make_block(0)])
            self.core = nn.ModuleList([make_block(i) for i in range(core_blocks)])
            self.recall = nn.Linear(dim, dim)  # reinjeta a entrada a cada iteração
            n_mix = 1 + core_blocks
        else:
            self.blocks = nn.ModuleList([make_block(i) for i in range(res_blocks if trunk in CONV_TRUNKS else blocks)])
            n_mix = blocks
        self.mixers = nn.ModuleList([DenseMix(dim, window) for _ in range(n_mix)]) if dense else None

        self.ln_out = nn.LayerNorm(dim)
        self.value = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.pq, self.pk = nn.Linear(dim, dim), nn.Linear(dim, dim)

    def run_block(self, block, mixer_i, states):
        x = self.mixers[mixer_i](states) if self.dense else states[-1]
        if self.checkpoint and self.training and not getattr(block, "no_checkpoint", False):
            # recalcula o bloco na retropropagação em vez de guardar seus intermediários
            states.append(torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False))
        else:
            states.append(block(x))

    def forward(self, boards, T=None):
        x = self.embed(boards) + self.pos
        if self.attack_in is not None:
            with torch.no_grad():
                counts = attack_counts(boards)
            x = x + self.attack_in(counts)
        states = [x]
        if self.recurrent:
            T = T or 4
            for blk in self.prelude:
                self.run_block(blk, 0, states)
            anchor = self.recall(states[-1])
            for _ in range(T):
                states[-1] = states[-1] + anchor
                for j, blk in enumerate(self.core):
                    self.run_block(blk, 1 + j, states)
        else:
            for i, blk in enumerate(self.blocks):
                self.run_block(blk, i, states)
        h = self.ln_out(states[-1])
        value = self.value(h.mean(dim=1)).squeeze(-1)
        policy = torch.einsum("bic,bjc->bij", self.pq(h), self.pk(h)) / math.sqrt(h.shape[-1])
        return value, policy.flatten(1)


def describe(args):
    layout = getattr(args, "layout", None)
    stream = args.stream or bool(layout and "S" in layout.upper())
    pillars = [name for name, on in (("escoamento", stream), ("conexoes", args.dense),
                                     ("recorrente", args.recurrent)) if on]
    name = "+".join(pillars) if pillars else "transformer"
    if getattr(args, "trunk", "padrao") in CONV_TRUNKS:
        name = args.trunk
    if getattr(args, "stream_variant", "completo") != "completo":
        name += "+" + args.stream_variant
    if getattr(args, "attn_bias", "estatico") == "dinamico":
        name += "+viesdinamico"
    if getattr(args, "attack_maps", False):
        name += "+ataques"
    for option in COLLISION_OPTIONS:
        if option in (getattr(args, "collision", None) or ()):
            name += "+" + option
    if layout:
        name += "_" + layout.upper()
    if getattr(args, "mask", False):
        name += "_mascara"
    return name
