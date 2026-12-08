"""
simbolico.py — Etapa 2 da metodologia: SOLUÇÃO EXATA com SymPy.

O que este módulo faz, na ordem em que se faria à mão numa prova:

    1. Monta o Lagrangiano  L = C − λ·(g − V).
    2. Calcula as derivadas parciais de L e iguala a zero  (∇L = 0).
       Isso é exatamente o sistema  ∇C = λ∇g  junto com  g = V.
    3. Resolve o sistema com LETRAS (a, b, V...), não com números.
       Assim obtemos a FÓRMULA geral e conferimos a que está na proposta.
    4. Confere o Teorema de Schwarz (C_rh = C_hr): é a garantia de que a
       Hessiana é simétrica, então o teste da 2ª derivada faz sentido.
    5. Classifica o ponto crítico:
         - lata: substitui h = V/(πr²) e olha o sinal de C''(r);
         - lata e caixa: Hessiana ORLADA (bordered Hessian).

Por que resolver com letras e não direto com números?
    Porque a resposta simbólica é a que vai para o relatório, e porque
    dá para provar que ela é IDÊNTICA à fórmula da proposta usando
    sp.simplify(diferença) == 0, em vez de comparar números com tolerância.

Desempenho: o sistema geral é resolvido uma única vez por processo
(functools.cache). Depois só fazemos substituição de valores, que é barata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import sympy as sp

from modelos import ParametrosCaixa, ParametrosLata, Solucao

# Símbolos declarados como POSITIVOS: isso é uma informação matemática
# importante para o SymPy. Com ela, ele descarta raízes negativas/complexas
# (que não fazem sentido para raio ou altura) e simplifica ∛, √ etc.
r, h, x, y, z = sp.symbols("r h x y z", positive=True)
a, b, p, q, V = sp.symbols("a b p q V", positive=True)
lam = sp.symbols("lambda", positive=True)


@dataclass
class RelatorioSimbolico:
    """Tudo o que a parte simbólica descobriu — pronto para ir ao relatório."""

    lagrangiano: sp.Expr
    equacoes: list[sp.Eq]
    solucao_geral: dict[str, sp.Expr]
    confere_com_proposta: bool
    schwarz_ok: bool
    hessiana_orlada: sp.Matrix          # já avaliada no ponto ótimo
    menores_orlados: list[float]        # menores principais usados no teste
    classificacao: str
    extras: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Ferramentas genéricas
# --------------------------------------------------------------------------- #


def verificar_schwarz(f: sp.Expr, variaveis: tuple[sp.Symbol, ...]) -> bool:
    """Confere f_uv = f_vu para todos os pares de variáveis (Teorema de Schwarz).

    As funções custo aqui são polinômios, então as derivadas mistas são
    contínuas e o teorema GARANTE a igualdade. Se este teste falhasse, o erro
    estaria no código, não na matemática — é o mesmo uso que fazemos na prova:
    "calculei f_xy ≠ f_yx numa função bem-comportada → errei alguma conta".
    """
    for i, u in enumerate(variaveis):
        for v in variaveis[i + 1:]:
            if sp.simplify(sp.diff(f, u, v) - sp.diff(f, v, u)) != 0:
                return False
    return True


def hessiana_orlada(L: sp.Expr, g: sp.Expr, variaveis: tuple[sp.Symbol, ...]) -> sp.Matrix:
    """Monta a Hessiana orlada para UMA restrição g = V:

              ┌  0     g_1    g_2   ...  ┐
        H̄  =  │ g_1   L_11   L_12  ...  │
              │ g_2   L_21   L_22  ...  │
              └ ...                     ┘

    A "borda" (primeira linha/coluna) é o gradiente da restrição; o miolo é a
    Hessiana do Lagrangiano. A borda existe porque não podemos andar em
    qualquer direção: só nas direções TANGENTES à restrição (∇g · d = 0).
    O teste olha a curvatura de L apenas nessas direções.
    """
    n = len(variaveis)
    M = sp.zeros(n + 1, n + 1)
    for i, vi in enumerate(variaveis):
        M[0, i + 1] = M[i + 1, 0] = sp.diff(g, vi)
        for j, vj in enumerate(variaveis):
            M[i + 1, j + 1] = sp.diff(L, vi, vj)
    return M


def classificar_por_hessiana_orlada(M: sp.Matrix, n: int, m: int = 1) -> tuple[list[float], str]:
    """Aplica o teste dos menores da Hessiana orlada.

    Para n variáveis e m restrições, olhamos os últimos (n − m) menores
    principais líderes, de ordem 2m+1 até n+m.
        - Todos com sinal (−1)^m          → MÍNIMO local com restrição.
        - Sinais alternando, começando por (−1)^(m+1) → MÁXIMO local.
        - Outro padrão                    → teste inconclusivo.

    Com m = 1 (uma restrição de volume), "mínimo" = todos NEGATIVOS.
    Lata (n=2): só det(H̄ 3×3).   Caixa (n=3): det 3×3 e det 4×4.
    """
    ordens = range(2 * m + 1, n + m + 1)
    menores = [float(M[:k, :k].det()) for k in ordens]

    if all((-1) ** m * d > 0 for d in menores):
        return menores, "mínimo local (com restrição)"
    if all((-1) ** (m + i + 1) * d > 0 for i, d in enumerate(menores)):
        return menores, "máximo local (com restrição)"
    return menores, "inconclusivo"


# --------------------------------------------------------------------------- #
# LATA
# --------------------------------------------------------------------------- #


@cache
def _lagrange_lata_geral():
    """Resolve o sistema de Lagrange da lata com letras (uma vez só)."""
    C = a * 2 * sp.pi * r * h + b * 2 * sp.pi * r**2
    g = sp.pi * r**2 * h
    L = C - lam * (g - V)

    # ∇L = 0  ⇔  { L_r = 0, L_h = 0, L_λ = 0 }.  L_λ = 0 é a própria restrição.
    equacoes = [sp.Eq(sp.diff(L, var), 0) for var in (r, h, lam)]
    sol = sp.solve(equacoes, [r, h, lam], dict=True)
    if len(sol) != 1:
        # Com símbolos positivos esperamos exatamente uma solução. Se o SymPy
        # mudar de comportamento numa versão futura, preferimos saber na hora.
        raise RuntimeError(f"Esperava 1 solução de Lagrange para a lata, obtive {len(sol)}.")
    return C, g, L, equacoes, sol[0]


def resolver_lata_simbolico(params: ParametrosLata) -> tuple[Solucao, RelatorioSimbolico]:
    C, g, L, equacoes, sol = _lagrange_lata_geral()

    # (3) Confere com a fórmula da proposta: r = ∛(aV/2πb) e h = 2(b/a)r.
    r_proposta = sp.cbrt(a * V / (2 * sp.pi * b))
    confere = (sp.simplify(sol[r] - r_proposta) == 0
               and sp.simplify(sol[h] - 2 * (b / a) * sol[r]) == 0)

    # Substitui os números do usuário.
    valores = {a: params.preco_lateral, b: params.preco_tampas, V: params.volume}
    r_num = sol[r].subs(valores)
    h_num = sol[h].subs(valores)
    lam_num = sol[lam].subs(valores)
    ponto = {r: r_num, h: h_num, lam: lam_num, **valores}

    # (5a) Teste da 2ª derivada em UMA variável (argumento da Seção 3.3).
    C_reduzida = sp.simplify(C.subs(h, V / (sp.pi * r**2)))   # 2aV/r + 2πb r²
    C2 = sp.diff(C_reduzida, r, 2)                            # 4aV/r³ + 4πb
    C2_no_otimo = float(C2.subs(ponto))

    # (5b) Hessiana orlada (mesmo resultado, pelo caminho de várias variáveis).
    M = hessiana_orlada(L, g, (r, h)).subs(ponto)
    menores, classe = classificar_por_hessiana_orlada(M, n=2)

    solucao = Solucao(
        metodo="SymPy (Lagrange simbólico)",
        dimensoes={"r": float(r_num), "h": float(h_num)},
        custo=float(C.subs(ponto)),
        multiplicadores={"lambda": float(lam_num)},
    )
    relatorio = RelatorioSimbolico(
        lagrangiano=L,
        equacoes=equacoes,
        solucao_geral={"r": sol[r], "h": sol[h], "lambda": sol[lam]},
        confere_com_proposta=confere,
        schwarz_ok=verificar_schwarz(C, (r, h)),
        hessiana_orlada=M,
        menores_orlados=menores,
        classificacao=classe,
        extras={"C_reduzida": C_reduzida, "C_segunda": C2, "C_segunda_no_otimo": C2_no_otimo},
    )
    return solucao, relatorio


# --------------------------------------------------------------------------- #
# CAIXA
# --------------------------------------------------------------------------- #


@cache
def _lagrange_caixa_geral():
    """Resolve o sistema de Lagrange da caixa com letras (uma vez só)."""
    C = p * 2 * x * y + q * (2 * x * z + 2 * y * z)
    g = x * y * z
    L = C - lam * (g - V)
    equacoes = [sp.Eq(sp.diff(L, var), 0) for var in (x, y, z, lam)]
    sol = sp.solve(equacoes, [x, y, z, lam], dict=True)
    if len(sol) != 1:
        raise RuntimeError(f"Esperava 1 solução de Lagrange para a caixa, obtive {len(sol)}.")
    return C, g, L, equacoes, sol[0]


def resolver_caixa_simbolico(params: ParametrosCaixa) -> tuple[Solucao, RelatorioSimbolico]:
    """Lagrange simbólico da caixa SEM o limite de altura.

    A extensão z ≤ z_max é uma restrição de DESIGUALDADE: Lagrange puro não a
    trata. Ela fica a cargo de modelos.otimo_caixa_formula (KKT) e do SciPy em
    numerico.py. Aqui o relatório indica se o ótimo livre viola o limite.
    """
    C, g, L, equacoes, sol = _lagrange_caixa_geral()

    x_proposta = sp.cbrt(q * V / p)
    confere = (sp.simplify(sol[x] - x_proposta) == 0
               and sp.simplify(sol[y] - x_proposta) == 0
               and sp.simplify(sol[z] - (p / q) * x_proposta) == 0)

    valores = {p: params.preco_fundo_tampa, q: params.preco_laterais, V: params.volume}
    ponto = {var: sol[var].subs(valores) for var in (x, y, z, lam)} | valores

    M = hessiana_orlada(L, g, (x, y, z)).subs(ponto)
    menores, classe = classificar_por_hessiana_orlada(M, n=3)

    z_num = float(ponto[z])
    viola = params.altura_maxima is not None and z_num > params.altura_maxima

    solucao = Solucao(
        metodo="SymPy (Lagrange simbólico, sem limite de altura)",
        dimensoes={"x": float(ponto[x]), "y": float(ponto[y]), "z": z_num},
        custo=float(C.subs(ponto)),
        multiplicadores={"lambda": float(ponto[lam])},
        info={"viola_altura_maxima": viola},
    )
    relatorio = RelatorioSimbolico(
        lagrangiano=L,
        equacoes=equacoes,
        solucao_geral={"x": sol[x], "y": sol[y], "z": sol[z], "lambda": sol[lam]},
        confere_com_proposta=confere,
        schwarz_ok=verificar_schwarz(C, (x, y, z)),
        hessiana_orlada=M,
        menores_orlados=menores,
        classificacao=classe,
    )
    return solucao, relatorio
