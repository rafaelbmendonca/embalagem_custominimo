"""
modelos.py — Etapa 1 da metodologia: MODELAGEM.

Este módulo é a "fonte da verdade" matemática do projeto. Tudo o que os outros
módulos fazem (SymPy, descida do gradiente, SciPy, gráficos) precisa concordar
com o que está aqui.

Convenções de unidade (valem para o projeto inteiro):
    - comprimentos em cm;
    - volume em cm³  (1 ml = 1 cm³, então "350 ml" vira volume=350);
    - preços por cm² de material, em qualquer moeda (R$/cm², ou "unidades").
      Com todos os preços iguais a 1, o "custo" é simplesmente a área em cm².

Decisão de projeto: cada embalagem tem
    1. uma dataclass imutável de PARÂMETROS (volume e preços), validada na criação;
    2. funções PURAS para custo, restrição e gradientes (sem estado escondido);
    3. a solução FECHADA (fórmula de Lagrange) — usada como referência nos testes.

Funções puras + dados imutáveis deixam o código fácil de testar e de comparar
entre métodos: o mesmo ponto (r, h) sempre dá o mesmo custo, em qualquer módulo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Estrutura comum de resposta
# --------------------------------------------------------------------------- #


@dataclass
class Solucao:
    """Resultado de um método de otimização, no mesmo formato para todos.

    Ter um formato único é o que permite montar a "tabela comparando os
    métodos" (Etapa 3) sem `if` espalhado pelo código.

    Atributos
    ---------
    metodo : nome legível do método ("Fórmula fechada", "SymPy", ...).
    dimensoes : nome da variável -> valor ótimo, ex. {"r": 3.82, "h": 7.64}.
    custo : valor da função custo no ótimo.
    multiplicadores : multiplicadores de Lagrange/KKT, ex. {"lambda": 0.52}.
    info : qualquer diagnóstico extra (iterações, convergiu?, etc.).
    """

    metodo: str
    dimensoes: dict[str, float]
    custo: float
    multiplicadores: dict[str, float] = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def _exigir_positivo(**valores: float) -> None:
    """Valida que todos os parâmetros físicos são estritamente positivos.

    Volume ou preço <= 0 não tem sentido físico e, pior, quebra as fórmulas
    (raiz cúbica de número negativo, divisão por zero). Falhar cedo, com uma
    mensagem clara, é muito melhor do que devolver NaN lá na frente.
    """
    for nome, valor in valores.items():
        if not (isinstance(valor, (int, float)) and math.isfinite(valor) and valor > 0):
            raise ValueError(f"'{nome}' precisa ser um número positivo (recebido: {valor!r}).")


# =========================================================================== #
# CASO 1 — LATA CILÍNDRICA (2 variáveis: r, h)
# =========================================================================== #
#
#   Custo:      C(r, h) = a · 2πrh  +  b · 2πr²
#                         ^^^^^^^^     ^^^^^^^^
#                         lateral      tampa + fundo (dois discos de área πr²)
#
#   Restrição:  g(r, h) = πr²h = V
#
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ParametrosLata:
    """Dados de entrada da lata.

    volume        : V, em cm³.
    preco_lateral : a, preço por cm² da chapa lateral.
    preco_tampas  : b, preço por cm² das tampas (topo e fundo).
    """

    volume: float
    preco_lateral: float = 1.0
    preco_tampas: float = 1.0

    def __post_init__(self) -> None:
        _exigir_positivo(volume=self.volume,
                         preco_lateral=self.preco_lateral,
                         preco_tampas=self.preco_tampas)


def area_lata(r: float, h: float) -> float:
    """Área total de material da lata, em cm² (custo com a = b = 1)."""
    return 2 * math.pi * r * h + 2 * math.pi * r**2


def custo_lata(r: float, h: float, p: ParametrosLata) -> float:
    """C(r, h) = a·2πrh + b·2πr²."""
    return p.preco_lateral * 2 * math.pi * r * h + p.preco_tampas * 2 * math.pi * r**2


def volume_lata(r: float, h: float) -> float:
    """g(r, h) = πr²h — o lado esquerdo da restrição."""
    return math.pi * r**2 * h


def gradiente_custo_lata(r: float, h: float, p: ParametrosLata) -> tuple[float, float]:
    """∇C(r, h) = (∂C/∂r, ∂C/∂h).

    Derivando termo a termo (as outras variáveis ficam "congeladas"):
        ∂C/∂r = a·2πh + b·4πr      (h é constante ao derivar em r)
        ∂C/∂h = a·2πr              (o termo b·2πr² não depende de h → some)
    """
    a, b = p.preco_lateral, p.preco_tampas
    return (2 * math.pi * a * h + 4 * math.pi * b * r,
            2 * math.pi * a * r)


def gradiente_volume_lata(r: float, h: float) -> tuple[float, float]:
    """∇g(r, h) = (2πrh, πr²)."""
    return (2 * math.pi * r * h, math.pi * r**2)


# --- Versão reduzida (1 variável) ------------------------------------------ #
#
# Usando a restrição para eliminar h:  h = V / (πr²).  Substituindo em C:
#
#     C(r) = a·2πr·V/(πr²) + b·2πr² = 2aV/r + 2πb·r²
#
# Isso transforma o problema COM restrição em 2 variáveis num problema SEM
# restrição em 1 variável. É assim que a Seção 3.3 da proposta faz o
# "argumento formal" do teste da 2ª derivada para a lata.


def altura_pela_restricao(r: float, volume: float) -> float:
    """h = V/(πr²): a altura que a restrição obriga para um dado raio."""
    return volume / (math.pi * r**2)


def custo_lata_reduzido(r: float, p: ParametrosLata) -> float:
    """C(r) = 2aV/r + 2πb·r²."""
    return 2 * p.preco_lateral * p.volume / r + 2 * math.pi * p.preco_tampas * r**2


def derivada_custo_lata_reduzido(r: float, p: ParametrosLata) -> float:
    """C'(r) = −2aV/r² + 4πb·r."""
    return -2 * p.preco_lateral * p.volume / r**2 + 4 * math.pi * p.preco_tampas * r


def segunda_derivada_custo_lata_reduzido(r: float, p: ParametrosLata) -> float:
    """C''(r) = 4aV/r³ + 4πb.

    Repare: os DOIS termos são positivos para qualquer r > 0. Então C é
    convexa em todo o domínio, e o único ponto crítico é o mínimo GLOBAL
    (não só local). Isso é mais forte que o teste da 2ª derivada no ponto.
    """
    return 4 * p.preco_lateral * p.volume / r**3 + 4 * math.pi * p.preco_tampas


def otimo_lata_formula(p: ParametrosLata) -> Solucao:
    """Solução fechada obtida por Lagrange (Seção 3.1 da proposta).

    Sistema de Lagrange  ∇C = λ∇g,  g = V:
        (1) a·2πh + b·4πr = λ·2πrh
        (2) a·2πr         = λ·πr²     →  λ = 2a/r
        (3) πr²h = V
    Levando λ = 2a/r em (1):  a·2πh + 4πbr = 4πah  →  h = 2(b/a)·r.
    Levando em (3):           πr²·2(b/a)r = V      →  r = ∛( aV / (2πb) ).

    Interpretação de λ (bom ponto para o relatório): λ = dC*/dV, ou seja,
    quanto o custo mínimo aumenta por cm³ a mais de volume.
    """
    a, b, V = p.preco_lateral, p.preco_tampas, p.volume
    r = (a * V / (2 * math.pi * b)) ** (1 / 3)
    h = 2 * (b / a) * r
    return Solucao(
        metodo="Fórmula fechada (Lagrange à mão)",
        dimensoes={"r": r, "h": h},
        custo=custo_lata(r, h, p),
        multiplicadores={"lambda": 2 * a / r},
    )


# =========================================================================== #
# CASO 2 — CAIXA RETANGULAR (3 variáveis: x, y, z)
# =========================================================================== #
#
#   Custo:      C(x, y, z) = p · 2xy  +  q · (2xz + 2yz)
#                            ^^^^^^^     ^^^^^^^^^^^^^^^
#                            fundo+tampa  quatro laterais
#
#   Restrição:  g(x, y, z) = xyz = V
#
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ParametrosCaixa:
    """Dados de entrada da caixa.

    volume          : V, em cm³.
    preco_fundo_tampa : p, preço por cm² do fundo e da tampa.
    preco_laterais  : q, preço por cm² das quatro laterais.
    altura_maxima   : z_max opcional (extensão da Seção 3.2). None = sem limite.
    """

    volume: float
    preco_fundo_tampa: float = 1.0
    preco_laterais: float = 1.0
    altura_maxima: float | None = None

    def __post_init__(self) -> None:
        _exigir_positivo(volume=self.volume,
                         preco_fundo_tampa=self.preco_fundo_tampa,
                         preco_laterais=self.preco_laterais)
        if self.altura_maxima is not None:
            _exigir_positivo(altura_maxima=self.altura_maxima)


def area_caixa(x: float, y: float, z: float) -> float:
    """Área total da caixa, em cm² (custo com p = q = 1)."""
    return 2 * x * y + 2 * x * z + 2 * y * z


def custo_caixa(x: float, y: float, z: float, p: ParametrosCaixa) -> float:
    """C(x, y, z) = p·2xy + q·(2xz + 2yz)."""
    return p.preco_fundo_tampa * 2 * x * y + p.preco_laterais * (2 * x * z + 2 * y * z)


def volume_caixa(x: float, y: float, z: float) -> float:
    """g(x, y, z) = xyz."""
    return x * y * z


def gradiente_custo_caixa(x: float, y: float, z: float,
                          p: ParametrosCaixa) -> tuple[float, float, float]:
    """∇C = (2py + 2qz,  2px + 2qz,  2q(x + y))."""
    P, Q = p.preco_fundo_tampa, p.preco_laterais
    return (2 * P * y + 2 * Q * z,
            2 * P * x + 2 * Q * z,
            2 * Q * (x + y))


def gradiente_volume_caixa(x: float, y: float, z: float) -> tuple[float, float, float]:
    """∇g = (yz, xz, xy)."""
    return (y * z, x * z, x * y)


# --- Versão reduzida (2 variáveis) ----------------------------------------- #
#
# Eliminando z = V/(xy):
#     C(x, y) = 2p·xy + 2qV·(1/y + 1/x)
# É essa função que a descida do gradiente minimiza (sem restrição).


def custo_caixa_reduzido(x: float, y: float, p: ParametrosCaixa) -> float:
    """C(x, y) = 2p·xy + 2qV·(1/x + 1/y)."""
    return (2 * p.preco_fundo_tampa * x * y
            + 2 * p.preco_laterais * p.volume * (1 / x + 1 / y))


def gradiente_custo_caixa_reduzido(x: float, y: float,
                                   p: ParametrosCaixa) -> tuple[float, float]:
    """∇C(x, y) = (2p·y − 2qV/x²,  2p·x − 2qV/y²)."""
    P, Q, V = p.preco_fundo_tampa, p.preco_laterais, p.volume
    return (2 * P * y - 2 * Q * V / x**2,
            2 * P * x - 2 * Q * V / y**2)


def otimo_caixa_formula(p: ParametrosCaixa) -> Solucao:
    """Solução fechada (Seção 3.2), incluindo a extensão z ≤ z_max.

    Sem limite de altura — sistema ∇C = λ∇g, xyz = V:
        (1) 2py + 2qz = λ·yz
        (2) 2px + 2qz = λ·xz
        (3) 2q(x + y) = λ·xy
    Multiplicando (1) por x e (2) por y, os lados direitos viram ambos λV;
    subtraindo: 2qz(x − y) = 0  →  x = y  (z > 0, q > 0).
    De (3): 4qx = λx²  →  λ = 4q/x.   Em (1): 2px + 2qz = 4qz  →  z = (p/q)x.
    Em xyz = V:  (p/q)x³ = V  →  x = y = ∛(qV/p).

    Com limite z ≤ z_max (condições de KKT):
        - Se o ótimo livre já respeita z* ≤ z_max, a restrição está "folgada"
          (inativa) e a resposta não muda: μ = 0.
        - Senão, o ótimo "bate no limite": z = z_max (restrição ATIVA).
          Sobra minimizar 2p·xy + 2q·z_max·(x + y) com xy = V/z_max fixo.
          Com o produto fixo, a soma x + y é mínima quando x = y
          (desigualdade das médias), então x = y = √(V/z_max).
          O multiplicador μ ≥ 0 sai da componente z de
              ∇C = λ∇g − μ·e_z   →   μ = λ·xy − 2q(x + y),
          com λ tirado da componente x. μ é o "preço sombra" da prateleira:
          quanto o custo cairia por cm a mais de altura permitida.
    """
    P, Q, V = p.preco_fundo_tampa, p.preco_laterais, p.volume
    x = (Q * V / P) ** (1 / 3)
    z = (P / Q) * x
    lam = 4 * Q / x

    if p.altura_maxima is None or z <= p.altura_maxima:
        return Solucao(
            metodo="Fórmula fechada (Lagrange à mão)",
            dimensoes={"x": x, "y": x, "z": z},
            custo=custo_caixa(x, x, z, p),
            multiplicadores={"lambda": lam, "mu": 0.0},
            info={"restricao_altura_ativa": False},
        )

    zm = p.altura_maxima
    s = math.sqrt(V / zm)
    lam = (2 * P * s + 2 * Q * zm) / (s * zm)        # componente x de ∇C = λ∇g − μe_z
    mu = lam * s * s - 2 * Q * (2 * s)               # componente z
    return Solucao(
        metodo="Fórmula fechada (KKT, altura no limite)",
        dimensoes={"x": s, "y": s, "z": zm},
        custo=custo_caixa(s, s, zm, p),
        multiplicadores={"lambda": lam, "mu": mu},
        info={"restricao_altura_ativa": True, "z_livre": z},
    )
