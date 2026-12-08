"""
numerico.py — Etapa 3 da metodologia: VALIDAÇÃO NUMÉRICA.

Dois métodos independentes de Lagrange, para conferir a resposta exata:

  A) Descida do gradiente, implementada do zero (para o relatório mostrar
     que entendemos o método, e não só chamamos uma biblioteca).
  B) SciPy (SLSQP), um otimizador profissional com restrições, que trabalha
     nas variáveis originais e aceita a extensão z ≤ z_max.

-----------------------------------------------------------------------------
A matemática por trás da descida do gradiente (Seção 4: derivada direcional)
-----------------------------------------------------------------------------
Para um vetor unitário u, a derivada direcional é

        D_u C = ∇C · u = |∇C|·|u|·cos θ = |∇C|·cos θ.

Ela é MÍNIMA (o mais negativa possível) quando cos θ = −1, ou seja, quando
u aponta contra o gradiente:  u = −∇C/|∇C|.  Então −∇C é a direção em que
o custo DESCE mais rápido, e o algoritmo é simplesmente

        x_{k+1} = x_k − t_k · ∇C(x_k).

Como escolher o passo t_k? Passo fixo é frágil (grande demais: diverge;
pequeno demais: leva uma eternidade). Usamos BUSCA LINEAR DE ARMIJO
("backtracking"): começamos com um passo t e o reduzimos pela metade até que

        C(x − t∇C) ≤ C(x) − α·t·|∇C|²          (α pequeno, ex. 10⁻⁴)

O lado direito é a aproximação linear (Taylor de 1ª ordem) usando a
derivada direcional, "afrouxada" pelo fator α. A condição exige uma descida
de verdade, proporcional ao que a derivada prometia.

E a restrição de volume? A descida do gradiente "pura" não lida com
restrições. Por isso usamos a versão REDUZIDA do custo (modelos.py), em que
a restrição já foi usada para eliminar uma variável:
    lata:  C(r)    = 2aV/r + 2πb·r²            (h = V/πr²)
    caixa: C(x, y) = 2p·xy + 2qV·(1/x + 1/y)   (z = V/xy)
Assim o problema vira SEM restrição e o método se aplica direto.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize

import modelos as m
from modelos import ParametrosCaixa, ParametrosLata, Solucao

Vetor = np.ndarray


# --------------------------------------------------------------------------- #
# A) Descida do gradiente genérica
# --------------------------------------------------------------------------- #


@dataclass
class ResultadoDescida:
    ponto: Vetor
    valor: float
    iteracoes: int
    convergiu: bool
    motivo: str
    trajetoria: list[Vetor] = field(default_factory=list)   # para desenhar o caminho


def descida_do_gradiente(
    f: Callable[[Vetor], float],
    grad: Callable[[Vetor], Vetor],
    x0: Sequence[float],
    *,
    tol: float = 1e-8,
    max_iter: int = 50_000,
    alpha: float = 1e-4,
    beta: float = 0.5,
    paciencia: int = 50,
) -> ResultadoDescida:
    """Minimiza f a partir de x0 com descida do gradiente + Armijo.

    Parâmetros
    ----------
    f, grad : função objetivo e seu gradiente (analítico, de modelos.py).
              f deve devolver +inf fora do domínio (ex.: raio ≤ 0); assim a
              busca linear rejeita automaticamente passos que saem do domínio.
    tol     : critério de parada RELATIVO: |∇f| ≤ tol·max(1, |f|).
              Relativo porque o custo pode ser 275 ou 2.750.000 dependendo
              do volume e da moeda — um limiar absoluto não serviria para os dois.
    alpha, beta : constantes de Armijo e fator de redução do passo.

    Critérios de parada (o primeiro que acontecer):
      1. gradiente pequeno (condição de 1ª ordem: ∇f ≈ 0)  → convergiu;
      2. ESTAGNAÇÃO: o custo não melhora há `paciencia` iterações → convergiu.
         Motivo: perto do mínimo, f(x+Δ) − f(x) ≈ ½·f''·Δ² (o termo linear
         some, pois f' ≈ 0). Com Δ/x ~ 10⁻⁸ essa diferença já fica abaixo
         da precisão do float de 64 bits (~10⁻¹⁶ relativo), e o computador
         simplesmente não consegue mais "ver" a descida. A precisão
         atingível em x é ~√ε ≈ 10⁻⁸ — insistir além disso só gasta tempo;
      3. estourou max_iter → NÃO convergiu (e avisamos).
    """
    xk = np.asarray(x0, dtype=float)
    fk = f(xk)
    if not math.isfinite(fk):
        raise ValueError("Ponto inicial fora do domínio (todas as dimensões devem ser > 0).")

    trajetoria = [xk.copy()]
    t = 1.0  # passo inicial; é adaptado ao longo das iterações
    melhor_f, ultima_melhora = fk, 0

    for k in range(1, max_iter + 1):
        gk = grad(xk)
        norma2 = float(gk @ gk)
        if math.sqrt(norma2) <= tol * max(1.0, abs(fk)):
            return ResultadoDescida(xk, fk, k - 1, True, "gradiente ≈ 0", trajetoria)

        # Backtracking: reduz t até satisfazer Armijo.
        while True:
            x_novo = xk - t * gk
            f_novo = f(x_novo)
            if f_novo <= fk - alpha * t * norma2:
                break
            t *= beta

        xk, fk = x_novo, f_novo
        trajetoria.append(xk.copy())

        if fk < melhor_f - 1e-15 * abs(melhor_f):
            melhor_f, ultima_melhora = fk, k
        elif k - ultima_melhora >= paciencia:
            return ResultadoDescida(xk, fk, k, True, "custo estagnou (limite do ponto flutuante)", trajetoria)

        # Heurística simples e eficaz: se o passo foi aceito, tente um maior na
        # próxima iteração. Evita ficar preso num passo minúsculo para sempre.
        t *= 2.0

    return ResultadoDescida(xk, fk, max_iter, False, "limite de iterações", trajetoria)


def _no_dominio(func: Callable[..., float]) -> Callable[[Vetor], float]:
    """Embrulha uma função custo para devolver +inf se alguma dimensão ≤ 0."""
    def f(v: Vetor) -> float:
        return func(*v) if np.all(v > 0) else math.inf
    return f


# --------------------------------------------------------------------------- #
# Lata
# --------------------------------------------------------------------------- #


def lata_descida_gradiente(params: ParametrosLata, r0: float | None = None) -> tuple[Solucao, ResultadoDescida]:
    """Minimiza C(r) = 2aV/r + 2πb·r² (problema reduzido, 1 variável).

    Ponto de partida padrão: r0 = ∛V. É uma escala natural do problema
    ("um cubo de volume V tem lado ∛V") e NÃO usa a fórmula de Lagrange,
    o que mantém o método realmente independente.
    """
    r0 = r0 if r0 is not None else params.volume ** (1 / 3)
    f = _no_dominio(lambda r: m.custo_lata_reduzido(r, params))
    grad = lambda v: np.array([m.derivada_custo_lata_reduzido(v[0], params)])

    res = descida_do_gradiente(f, grad, [r0])
    r = float(res.ponto[0])
    hh = m.altura_pela_restricao(r, params.volume)
    sol = Solucao(
        metodo="Descida do gradiente (Armijo)",
        dimensoes={"r": r, "h": hh},
        custo=m.custo_lata(r, hh, params),
        info={"iteracoes": res.iteracoes, "convergiu": res.convergiu, "motivo": res.motivo},
    )
    return sol, res


def _slsqp_adimensional(custo, grad_custo, volume_fn, grad_volume_fn, V: float,
                        pontos_iniciais: Sequence[Sequence[float]],
                        extras: list[dict] | None = None):
    """Roda o SLSQP em variáveis ADIMENSIONAIS  u = dimensões / ∛V, com multi-start.

    1) Adimensionalização. Otimizadores usam tolerâncias fixas (ex. 10⁻¹⁵).
       Uma lata de 0,5 cm³ tem raio ~0,6 cm; um tanque de 1 m³ tem raio
       ~50 cm. Dividindo por c = ∛V, todo problema vira "de tamanho ~1".
       É a mesma ideia de adimensionalizar equações em Física.

       Regra da cadeia para a mudança de variável v = c·u:
           custo_u(u)  = C(c·u) / c²           (área escala com c²)
           ∇custo_u(u) = ∇C(c·u) · c / c² = ∇C(c·u) / c
           restrição   = g(c·u)/V − 1,   ∇ = ∇g(c·u) · c / V

    2) Multi-start. Nos testes, com tampa 10× mais barata que a lateral
       (lata larga e baixa), o SLSQP partindo de um único ponto INVIÁVEL
       parava 23% longe do ótimo dizendo "sucesso". Partir de vários pontos
       VIÁVEIS (que já satisfazem o volume) e ficar com o melhor resolve, e
       custa milissegundos. Lição para o relatório: "converged" de uma
       biblioteca não é prova — por isso comparamos três métodos.
    """
    c = V ** (1 / 3)
    restricoes = [{
        "type": "eq",
        "fun": lambda u: volume_fn(*(c * u)) / V - 1,
        "jac": lambda u: np.array(grad_volume_fn(*(c * u))) * c / V,
    }] + (extras or [])

    melhor = None
    for u0 in pontos_iniciais:
        res = minimize(
            lambda u: custo(*(c * u)) / c**2,
            np.asarray(u0, dtype=float),
            jac=lambda u: np.array(grad_custo(*(c * u))) / c,
            method="SLSQP",
            bounds=[(1e-9, None)] * len(u0),
            constraints=restricoes,
            options={"ftol": 1e-15, "maxiter": 1000},
        )
        if res.success and (melhor is None or res.fun < melhor.fun):
            melhor = res
    if melhor is None:            # nenhum ponto convergiu: devolve o último, marcado como falha
        melhor = res
    return c * melhor.x, melhor


def lata_scipy(params: ParametrosLata) -> Solucao:
    """SLSQP nas variáveis originais (r, h) com a restrição de igualdade πr²h = V."""
    v, res = _slsqp_adimensional(
        lambda r, h: m.custo_lata(r, h, params),
        lambda r, h: m.gradiente_custo_lata(r, h, params),
        m.volume_lata, m.gradiente_volume_lata,
        params.volume,
        # Pontos viáveis em unidades de c: escolhe o raio u_r e a altura sai
        # da restrição, u_h = 1/(π·u_r²). Latas "pizza", "quadrada" e "canudo".
        pontos_iniciais=[[k, 1 / (math.pi * k**2)] for k in (1.2, 0.6, 0.3)],
    )
    r, hh = map(float, v)
    return Solucao("SciPy (SLSQP com restrição)", {"r": r, "h": hh}, m.custo_lata(r, hh, params),
                   info={"convergiu": bool(res.success), "mensagem": res.message})


# --------------------------------------------------------------------------- #
# Caixa
# --------------------------------------------------------------------------- #


def caixa_descida_gradiente(params: ParametrosCaixa,
                            x0: Sequence[float] | None = None) -> tuple[Solucao, ResultadoDescida]:
    """Descida do gradiente para a caixa, inclusive com o limite z ≤ z_max.

    Estratégia "interior, depois fronteira" — a mesma dos exercícios de
    extremos em região fechada da Lista 6:

      1. INTERIOR: minimiza C(x, y) = 2p·xy + 2qV(1/x + 1/y), sem limite.
         Se o z = V/(xy) resultante respeita z ≤ z_max, acabou.
      2. FRONTEIRA: senão, o ótimo está em z = z_max. Fixando z = z_max e
         usando y = V/(z_max·x), sobra uma função de UMA variável:
             C(x) = 2pV/z_max + 2q·z_max·(x + V/(z_max·x))
         que minimizamos de novo por descida do gradiente.

    O ponto inicial padrão é propositalmente NÃO simétrico (x ≠ y): se a
    descida terminar com x = y, isso é uma confirmação independente de que a
    base quadrada é ótima — e não um artefato de termos começado em x = y.
    """
    P, Q, V, zm = params.preco_fundo_tampa, params.preco_laterais, params.volume, params.altura_maxima
    c = V ** (1 / 3)
    x0 = x0 if x0 is not None else [1.5 * c, 0.6 * c]

    # 1) Interior
    f = _no_dominio(lambda x, y: m.custo_caixa_reduzido(x, y, params))
    grad = lambda v: np.array(m.gradiente_custo_caixa_reduzido(v[0], v[1], params))
    res = descida_do_gradiente(f, grad, x0)
    x, y = map(float, res.ponto)
    z = V / (x * y)
    regiao = "interior"

    # 2) Fronteira z = z_max (só se o ótimo interior violar a prateleira)
    if zm is not None and z > zm:
        f1 = _no_dominio(lambda x: 2 * P * V / zm + 2 * Q * zm * (x + V / (zm * x)))
        g1 = lambda v: np.array([2 * Q * zm * (1 - V / (zm * v[0] ** 2))])
        res = descida_do_gradiente(f1, g1, [x0[0]])
        x = float(res.ponto[0])
        y, z = V / (zm * x), zm
        regiao = "fronteira z = z_max"

    sol = Solucao(
        metodo="Descida do gradiente (Armijo)",
        dimensoes={"x": x, "y": y, "z": z},
        custo=m.custo_caixa(x, y, z, params),
        info={"iteracoes": res.iteracoes, "convergiu": res.convergiu,
              "motivo": res.motivo, "regiao": regiao},
    )
    return sol, res


def caixa_scipy(params: ParametrosCaixa) -> Solucao:
    """SLSQP com xyz = V e, se houver, a desigualdade z ≤ z_max.

    Para o SciPy, restrição de desigualdade é escrita como  fun(u) ≥ 0.
    Em variáveis adimensionais (z = c·u_z),  z ≤ z_max  vira  z_max/c − u_z ≥ 0.
    """
    c = params.volume ** (1 / 3)
    extras = []
    if params.altura_maxima is not None:
        zm_u = params.altura_maxima / c
        extras.append({"type": "ineq",
                       "fun": lambda u: zm_u - u[2],
                       "jac": lambda u: np.array([0.0, 0.0, -1.0])})

    v, res = _slsqp_adimensional(
        lambda x, y, z: m.custo_caixa(x, y, z, params),
        lambda x, y, z: m.gradiente_custo_caixa(x, y, z, params),
        m.volume_caixa, m.gradiente_volume_caixa,
        params.volume,
        # Pontos viáveis (u_x·u_y·u_z = 1), de propósito com base NÃO quadrada.
        pontos_iniciais=[[kx, ky, 1 / (kx * ky)] for kx, ky in ((1.6, 0.9), (0.7, 1.1), (2.5, 2.0))],
        extras=extras,
    )
    x, y, z = map(float, v)
    return Solucao("SciPy (SLSQP com restrição)", {"x": x, "y": y, "z": z},
                   m.custo_caixa(x, y, z, params),
                   info={"convergiu": bool(res.success), "mensagem": res.message})


# --------------------------------------------------------------------------- #
# Tabela comparando os métodos (resultado da Etapa 3)
# --------------------------------------------------------------------------- #


def erro_relativo_maximo(sol: Solucao, ref: Solucao) -> float:
    """Maior erro relativo entre as dimensões e o custo de sol e da referência."""
    erros = [abs(sol.dimensoes[k] - v) / abs(v) for k, v in ref.dimensoes.items()]
    erros.append(abs(sol.custo - ref.custo) / abs(ref.custo))
    return max(erros)


def tabela_comparativa(solucoes: list[Solucao], referencia: Solucao) -> str:
    """Monta uma tabela em texto (pronta para o terminal e para o relatório)."""
    variaveis = list(referencia.dimensoes)
    cab = f"{'Método':<48}" + "".join(f"{v:>11}" for v in variaveis) + f"{'Custo':>13}{'Erro rel.':>12}"
    linhas = [cab, "-" * len(cab)]
    for s in solucoes:
        dims = "".join(f"{s.dimensoes[v]:>11.5f}" for v in variaveis)
        linhas.append(f"{s.metodo:<48}{dims}{s.custo:>13.5f}{erro_relativo_maximo(s, referencia):>12.1e}")
    return "\n".join(linhas)
