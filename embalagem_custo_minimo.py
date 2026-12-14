"""
EMBALAGEM DE CUSTO MÍNIMO — MATA95 · Complemento de Cálculo

Pergunta: dado um volume fixo e o preço de cada parte do material,
quais as dimensões da lata e da caixa mais baratas?

Roteiro do arquivo (mesma ordem da metodologia da proposta):
    1. Modelo        → funções custo e restrição
    2. Solução exata → fórmulas de Lagrange + SymPy + teste da 2ª derivada
    3. Validação     → descida do gradiente e SciPy
    4. Gráficos      → curvas de nível, sensibilidade e caixa 3D
    5. Real × ideal  → quanto uma embalagem medida gasta a mais
    6. Interface     → modo interativo, linha de comando e testes

Como rodar: veja COMO_EXECUTAR.md
Unidades: cm, cm³ (1 ml = 1 cm³) e preço por cm² de material.
"""

import argparse
import math
import sys
from functools import cache
from pathlib import Path

import matplotlib
import numpy as np
import sympy as sp
from scipy.optimize import minimize

LINHA = "=" * 76


# =========================================================================== #
# 1. MODELO
# =========================================================================== #
#   Lata:  C(r, h)    = a·2πrh + b·2πr²          restrição: πr²h = V
#   Caixa: C(x, y, z) = p·2xy  + q·(2xz + 2yz)   restrição: xyz  = V

def custo_lata(r, h, a, b):
    return a * 2 * math.pi * r * h + b * 2 * math.pi * r**2   # lateral + (tampa + fundo)


def custo_caixa(x, y, z, p, q):
    return p * 2 * x * y + q * (2 * x * z + 2 * y * z)         # (fundo + tampa) + 4 laterais


# =========================================================================== #
# 2. SOLUÇÃO EXATA
# =========================================================================== #

def otimo_lata(V, a, b):
    """Fórmula obtida por Lagrange: r = ∛(aV/2πb) e h = 2(b/a)·r."""
    r = (a * V / (2 * math.pi * b)) ** (1 / 3)
    h = 2 * (b / a) * r
    lam = 2 * a / r                  # λ = dC*/dV: quanto o custo mínimo sobe por cm³ a mais
    return r, h, lam


def otimo_caixa(V, p, q, z_max=None):
    """Fórmula de Lagrange: x = y = ∛(qV/p), z = (p/q)·x.
    Com prateleira (z ≤ z_max), se o ótimo livre não couber, ele 'bate no limite'."""
    x = (q * V / p) ** (1 / 3)
    z = (p / q) * x
    if z_max is None or z <= z_max:
        return x, x, z, 0.0          # limite folgado → μ = 0

    # Limite ATIVO: z = z_max e xy = V/z_max. Com o produto fixo, x + y é mínimo com x = y.
    s = math.sqrt(V / z_max)
    lam = (2 * p * s + 2 * q * z_max) / (s * z_max)
    mu = lam * s * s - 4 * q * s     # KKT: μ = quanto o custo cairia por cm a mais de prateleira
    return s, s, z_max, mu


@cache  # o sistema com letras é resolvido uma única vez
def lagrange_simbolico(caso):
    """Resolve ∇L = 0 com LETRAS (a, b, V...) para provar a fórmula geral."""
    V, lam = sp.symbols("V lambda", positive=True)       # positive=True descarta raízes negativas
    if caso == "lata":
        r, h, a, b = sp.symbols("r h a b", positive=True)
        variaveis, precos = (r, h), (a, b)
        C, g = a * 2 * sp.pi * r * h + b * 2 * sp.pi * r**2, sp.pi * r**2 * h
    else:
        x, y, z, p, q = sp.symbols("x y z p q", positive=True)
        variaveis, precos = (x, y, z), (p, q)
        C, g = p * 2 * x * y + q * (2 * x * z + 2 * y * z), x * y * z

    L = C - lam * (g - V)                                               # Lagrangiano
    equacoes = [sp.diff(L, v) for v in (*variaveis, lam)]               # ∇L = 0  ⇔  ∇C = λ∇g e g = V
    solucao = sp.solve(equacoes, [*variaveis, lam], dict=True)[0]

    # Teorema de Schwarz: derivadas mistas iguais → Hessiana simétrica
    schwarz = all(sp.simplify(sp.diff(C, u, v) - sp.diff(C, v, u)) == 0
                  for i, u in enumerate(variaveis) for v in variaveis[i + 1:])

    # Hessiana orlada: borda = ∇g, miolo = Hessiana do Lagrangiano
    n = len(variaveis)
    H = sp.zeros(n + 1, n + 1)
    for i, vi in enumerate(variaveis):
        H[0, i + 1] = H[i + 1, 0] = sp.diff(g, vi)
        for j, vj in enumerate(variaveis):
            H[i + 1, j + 1] = sp.diff(L, vi, vj)

    return dict(variaveis=variaveis, precos=precos, V=V, lam=lam,
                solucao=solucao, schwarz=schwarz, hessiana=H)


def analise_simbolica(caso, V, preco1, preco2):
    """Substitui os números do usuário na solução com letras e classifica o ponto."""
    S = lagrange_simbolico(caso)
    valores = {S["V"]: V, S["precos"][0]: preco1, S["precos"][1]: preco2}
    ponto = {k: v.subs(valores) for k, v in S["solucao"].items()} | valores

    # Com 1 restrição, é MÍNIMO se os menores de ordem 3 até n+1 forem todos negativos
    n = len(S["variaveis"])
    menores = [float(S["hessiana"][:k, :k].subs(ponto).det()) for k in range(3, n + 2)]

    # Fórmula "legível": elevando ao cubo as potências 1/3 somem (r³ = aV/2πb)
    v1, v_ult = S["variaveis"][0], S["variaveis"][-1]
    cubo = sp.simplify(S["solucao"][v1] ** 3)
    razao = sp.simplify(S["solucao"][v_ult] / S["solucao"][v1])

    return dict(dimensoes=[float(ponto[v]) for v in S["variaveis"]],
                formula=(f"{v1} = ∛( {_bonito(cubo)} )", f"{v_ult} = ({_bonito(razao)}) · {v1}"),
                schwarz=S["schwarz"], menores=menores, minimo=all(d < 0 for d in menores))


def _bonito(expr):
    return sp.sstr(expr).replace("**", "^").replace("*", "·").replace("pi", "π")


# =========================================================================== #
# 3. VALIDAÇÃO NUMÉRICA
# =========================================================================== #

def descida_gradiente(f, grad, x0, tol=1e-8, max_iter=50_000):
    """x ← x − t·∇f(x).  −∇f é a direção de MAIOR descida, pois a derivada direcional
    D_u f = |∇f|·cos θ é mínima com θ = 180°. O passo t é ajustado pela regra de Armijo."""
    x = np.array(x0, dtype=float)
    fx, t = f(x), 1.0
    trajetoria, melhor, ultima_melhora = [x.copy()], fx, 0

    for k in range(1, max_iter + 1):
        g = grad(x)
        if np.linalg.norm(g) <= tol * max(1.0, abs(fx)):        # ∇f ≈ 0 → ponto crítico
            return x, k - 1, trajetoria

        # Armijo: diminui t até o custo cair pelo menos o que a derivada "prometia"
        while not f(x - t * g) <= fx - 1e-4 * t * (g @ g):
            t /= 2
        x = x - t * g
        fx = f(x)
        trajetoria.append(x.copy())
        t *= 2                                                   # tenta um passo maior na próxima

        # Perto do mínimo o float de 64 bits já não "enxerga" a descida: paramos por estagnação
        if fx < melhor - 1e-15 * abs(melhor):
            melhor, ultima_melhora = fx, k
        elif k - ultima_melhora >= 50:
            return x, k, trajetoria
    return x, max_iter, trajetoria


def no_dominio(func):
    """Fora do domínio (alguma medida ≤ 0) o custo é infinito → Armijo rejeita o passo."""
    return lambda v: func(*v) if np.all(v > 0) else math.inf


def lata_por_gradiente(V, a, b):
    # Usando h = V/(πr²), o problema vira SEM restrição: C(r) = 2aV/r + 2πb·r²
    f = no_dominio(lambda r: 2 * a * V / r + 2 * math.pi * b * r**2)
    grad = lambda v: np.array([-2 * a * V / v[0] ** 2 + 4 * math.pi * b * v[0]])
    sol, iters, traj = descida_gradiente(f, grad, [V ** (1 / 3)])
    r = sol[0]
    return r, V / (math.pi * r**2), iters, [p[0] for p in traj]


def caixa_por_gradiente(V, p, q, z_max=None):
    # Interior: com z = V/(xy), C(x, y) = 2p·xy + 2qV(1/x + 1/y). Partida com x ≠ y de propósito.
    f = no_dominio(lambda x, y: 2 * p * x * y + 2 * q * V * (1 / x + 1 / y))
    grad = lambda v: np.array([2 * p * v[1] - 2 * q * V / v[0] ** 2,
                               2 * p * v[0] - 2 * q * V / v[1] ** 2])
    c = V ** (1 / 3)
    (x, y), iters, _ = descida_gradiente(f, grad, [1.5 * c, 0.6 * c])
    z = V / (x * y)

    # Fronteira: se violou a prateleira, fixa z = z_max e minimiza só em x (y = V/(z_max·x))
    if z_max is not None and z > z_max:
        f1 = no_dominio(lambda x: 2 * q * z_max * (x + V / (z_max * x)))
        g1 = lambda v: np.array([2 * q * z_max * (1 - V / (z_max * v[0] ** 2))])
        (x,), iters, _ = descida_gradiente(f1, g1, [1.5 * c])
        y, z = V / (z_max * x), z_max
    return x, y, z, iters


def otimo_scipy(custo, volume, V, n, z_max=None):
    """SLSQP com a restrição de volume (e z ≤ z_max, se houver).
    Trabalha com u = medida/∛V e custo dividido por uma escala, para todo problema
    ter 'tamanho ~1' (senão ele falha com preços altos), e parte de
    vários pontos viáveis: com um único ponto ele chegou a parar 23% longe do ótimo."""
    c = V ** (1 / 3)
    restricoes = [{"type": "eq", "fun": lambda u: volume(*(c * u)) / V - 1}]
    if z_max is not None:
        restricoes.append({"type": "ineq", "fun": lambda u: z_max / c - u[-1]})   # z_max − z ≥ 0

    partidas = ([[k, 1 / (math.pi * k**2)] for k in (1.2, 0.6, 0.3)] if n == 2
                else [[kx, ky, 1 / (kx * ky)] for kx, ky in ((1.6, 0.9), (0.7, 1.1), (2.5, 2.0))])
    escala = custo(*(c * np.array(partidas[0])))        # divide o custo para ele ficar perto de 1
    melhor = None
    for u0 in partidas:
        res = minimize(lambda u: custo(*(c * u)) / escala, u0, method="SLSQP",
                       bounds=[(1e-9, None)] * n, constraints=restricoes,
                       options={"ftol": 1e-15, "maxiter": 1000})
        if res.success and (melhor is None or res.fun < melhor.fun):
            melhor = res
    return c * (melhor or res).x                  # se nenhuma partida "convergiu", usa a última


# =========================================================================== #
# 4. GRÁFICOS
# =========================================================================== #

def grafico_curvas_nivel(V, a, b, trajetoria=None, real=None, arquivo=None):
    import matplotlib.pyplot as plt
    r0, h0, _ = otimo_lata(V, a, b)
    C0 = custo_lata(r0, h0, a, b)
    R, H = np.meshgrid(np.linspace(0.35 * r0, 2.2 * r0, 400), np.linspace(0.12 * h0, 3.4 * h0, 400))

    fig, ax = plt.subplots(figsize=(8, 5.6))
    cs = ax.contour(R, H, custo_lata(R, H, a, b), levels=C0 * np.array([0.6, 0.8, 1, 1.3, 1.7, 2.2, 2.9]),
                    colors="0.55", linewidths=0.9)                       # latas de MESMO custo
    ax.clabel(cs, fmt="%.0f", fontsize=8)

    rr = np.linspace(R.min(), R.max(), 600)
    hh = V / (np.pi * rr**2)
    ok = hh <= H.max()
    ax.plot(rr[ok], hh[ok], color="#c2410c", lw=2.4, label=f"Restrição: volume = {V:.0f} cm³")

    # No ótimo a restrição TANGENCIA uma curva de nível ⇔ ∇C ∥ ∇g (equação de Lagrange)
    esc = 0.28 * (R.max() - R.min())
    for vetor, estilo in (((2*np.pi*a*h0 + 4*np.pi*b*r0, 2*np.pi*a*r0), "-"),    # ∇C
                          ((2*np.pi*r0*h0, np.pi*r0**2), "--")):                  # ∇g
        v = np.array(vetor) / np.linalg.norm(vetor) * esc
        ax.annotate("", xy=(r0 + v[0], h0 + v[1]), xytext=(r0, h0),
                    arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.6, ls=estilo))
    ax.text(r0 + esc * 1.02, h0, "∇C ∥ ∇g", color="#1d4ed8", fontsize=9, va="center")

    if trajetoria:
        tr = np.array(trajetoria)
        ax.scatter(tr, V / (np.pi * tr**2), c=np.arange(len(tr)), cmap="Greens", vmin=-3, s=22,
                   edgecolors="#166534", lw=0.5, zorder=3, label=f"Descida do gradiente ({len(tr) - 1} passos)")
    ax.plot(r0, h0, "o", ms=9, color="#1d4ed8", label=f"Ótimo: r ≈ {r0:.2f} cm, h ≈ {h0:.2f} cm")
    if real:
        ax.plot(*real, "s", ms=8, color="#6b7280", label=f"Real: r = {real[0]:.2f}, h = {real[1]:.2f}")

    ax.set(xlabel="raio r (cm)", ylabel="altura h (cm)", xlim=(R.min(), R.max()), ylim=(H.min(), H.max()),
           title=f"Curvas de nível do custo — lata de {V:.0f} cm³ (a = {a:g}, b = {b:g})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    _salvar(fig, arquivo)


def grafico_sensibilidade(razao_real=None, arquivo=None):
    """Como h = 2(b/a)r, a proporção ótima é h/d = b/a: uma reta, qualquer que seja o volume."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    k = np.linspace(0.25, 4, 200)
    ax.plot(k, k, color="#1d4ed8", lw=2, label="Ótimo: h/d = b/a")
    ax.axhline(1, color="0.7", ls=":", lw=1)
    ax.annotate("preços iguais → h = d", (1, 1), (1.4, 0.55), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="0.4"))
    if razao_real:
        ax.axhline(razao_real, color="#6b7280", ls="--", lw=1.2, label=f"Lata real: h/d = {razao_real:.2f}")
        ax.plot(razao_real, razao_real, "s", color="#6b7280")
        ax.annotate(f"seria ótima se a tampa custasse\n{razao_real:.2f}× o preço da lateral",
                    (razao_real, razao_real), (razao_real + 0.25, razao_real - 0.9), fontsize=8,
                    arrowprops=dict(arrowstyle="->", color="#6b7280"))
    ax.set(xlabel="b/a  (preço da tampa ÷ preço da lateral)", ylabel="altura ÷ diâmetro",
           title="Como o formato ideal da lata muda com o preço da tampa")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    _salvar(fig, arquivo)


def grafico_caixa_3d(dims_otimo, dims_real=None, titulo="", arquivo=None):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def faces(dx, dy, dz, ox):
        v = np.array([[ox + i * dx, j * dy, k * dz] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        return [v[list(f)] for f in [(0, 2, 6, 4), (1, 3, 7, 5), (0, 1, 5, 4), (2, 3, 7, 6), (0, 1, 3, 2), (4, 5, 7, 6)]]

    caixas = [(dims_otimo, 0, "#1d4ed8", "Ótima")]
    if dims_real:
        caixas.append((dims_real, dims_otimo[0] * 1.35, "#6b7280", "Real"))   # desenhada ao lado

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    lado = max(max(d) + ox for d, ox, _, _ in caixas)
    for i, (d, ox, cor, nome) in enumerate(caixas):
        ax.add_collection3d(Poly3DCollection(faces(*d, ox), facecolor=cor, edgecolor="k", alpha=0.35, lw=0.8))
        ax.text2D(0.02, 0.95 - 0.06 * i, f"■ {nome}: {d[0]:.2f} × {d[1]:.2f} × {d[2]:.2f} cm",
                  transform=ax.transAxes, color=cor, fontsize=10, fontweight="bold")
    ax.set(xlim=(0, lado), ylim=(0, lado), zlim=(0, lado), xlabel="x (cm)", ylabel="y (cm)",
           zlabel="z (cm)", title=titulo)
    ax.set_box_aspect((1, 1, 1))                     # sem isso o cubo não parece cubo
    _salvar(fig, arquivo)


def _salvar(fig, arquivo):
    if arquivo:
        Path(arquivo).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(arquivo, dpi=160, bbox_inches="tight")


# =========================================================================== #
# 5. RELATÓRIOS (junta as etapas e compara com a embalagem real)
# =========================================================================== #

def titulo(texto):
    print(f"\n{LINHA}\n{texto}\n{LINHA}")


def tabela(nomes, linhas):
    print(f"  {'Método':<34}" + "".join(f"{n:>11}" for n in nomes) + f"{'Custo':>12}")
    for metodo, valores, custo in linhas:
        print(f"  {metodo:<34}" + "".join(f"{v:>11.5f}" for v in valores) + f"{custo:>12.4f}")


def relatorio_lata(V, a=1.0, b=1.0, real=None, pasta=None, mostrar=False):
    """real = (diâmetro, altura) de uma lata medida, em cm."""
    titulo(f"1. MODELO — lata de {V:g} cm³")
    print(f"  Custo C(r, h) = {a:g}·2πrh + {b:g}·2πr²     Restrição: πr²h = {V:g}")

    titulo("2. SOLUÇÃO EXATA (Lagrange com SymPy)")
    S = analise_simbolica("lata", V, a, b)
    r, h, lam = otimo_lata(V, a, b)
    print("  Fórmula geral:  " + "   e   ".join(S["formula"]))
    print(f"  Schwarz (C_rh = C_hr): {'ok' if S['schwarz'] else 'FALHOU'}")
    print(f"  2ª derivada em 1 variável: C''(r*) = 4aV/r³ + 4πb = {4*a*V/r**3 + 4*math.pi*b:.4f} > 0 → mínimo")
    print(f"  Hessiana orlada: det = {S['menores'][0]:.4g} < 0 → {'MÍNIMO' if S['minimo'] else 'não é mínimo'}")
    print(f"  λ = {lam:.5f}  (custo extra por cm³ a mais de volume)")

    titulo("3. VALIDAÇÃO NUMÉRICA (as três respostas precisam bater)")
    r_gd, h_gd, iters, traj = lata_por_gradiente(V, a, b)
    r_sp, h_sp = otimo_scipy(lambda r, h: custo_lata(r, h, a, b), lambda r, h: math.pi * r**2 * h, V, 2)
    tabela(["r", "h"], [("Fórmula de Lagrange", (r, h), custo_lata(r, h, a, b)),
                        ("SymPy", S["dimensoes"], custo_lata(*S["dimensoes"], a, b)),
                        (f"Descida do gradiente ({iters} it.)", (r_gd, h_gd), custo_lata(r_gd, h_gd, a, b)),
                        ("SciPy (SLSQP)", (r_sp, h_sp), custo_lata(r_sp, h_sp, a, b))])
    print(f"\n  Proporção ótima: altura/diâmetro = {h / (2 * r):.3f}  (igual a b/a = {b / a:.3f})")

    if real:
        d, h_real = real
        V_real = math.pi * (d / 2) ** 2 * h_real                     # compara com o MESMO volume
        r_o, h_o, _ = otimo_lata(V_real, a, b)
        c_real, c_ot = custo_lata(d / 2, h_real, a, b), custo_lata(r_o, h_o, a, b)
    if pasta or mostrar:
        titulo("4. GRÁFICOS")
        p = Path(pasta) if pasta else None
        if real:
            grafico_curvas_nivel(V_real, a, b, real=(d / 2, h_real), arquivo=p and p / "lata_curvas_nivel.png")
        else:
            grafico_curvas_nivel(V, a, b, trajetoria=traj, arquivo=p and p / "lata_curvas_nivel.png")
        grafico_sensibilidade(h_real / d if real else None, arquivo=p and p / "lata_sensibilidade.png")
        print(f"  Figuras salvas em: {p}" if p else "  Abrindo as janelas dos gráficos...")
    if real:
        titulo("5. LATA REAL × IDEAL")
        print(f"  Volume medido: {V_real:.1f} cm³")
        print(f"  Real:  r = {d/2:.2f}, h = {h_real:.2f} cm → custo {c_real:.2f}")
        print(f"  Ótima: r = {r_o:.2f}, h = {h_o:.2f} cm → custo {c_ot:.2f}")
        print(f"  A real gasta {100 * (c_real / c_ot - 1):.1f}% a mais que a ótima.")
        print(f"  Ela seria ótima se a tampa custasse {h_real / d:.2f}× o preço da lateral.")
    if mostrar:
        import matplotlib.pyplot as plt
        plt.show()


def relatorio_caixa(V, p=1.0, q=1.0, z_max=None, real=None, pasta=None, mostrar=False):
    """real = (comprimento, largura, altura) de uma caixa medida, em cm."""
    titulo(f"1. MODELO — caixa de {V:g} cm³")
    print(f"  Custo C(x, y, z) = {p:g}·2xy + {q:g}·(2xz + 2yz)     Restrição: xyz = {V:g}"
          + (f"  e  z ≤ {z_max:g}" if z_max else ""))

    titulo("2. SOLUÇÃO EXATA (Lagrange com SymPy)")
    S = analise_simbolica("caixa", V, p, q)
    x, y, z, mu = otimo_caixa(V, p, q, z_max)
    print("  Fórmula geral:  " + "   e   ".join(S["formula"]) + "   (y = x)")
    print(f"  Schwarz (derivadas mistas iguais): {'ok' if S['schwarz'] else 'FALHOU'}")
    print(f"  Hessiana orlada 4×4: menores = {[round(m, 1) for m in S['menores']]} "
          f"→ {'MÍNIMO' if S['minimo'] else 'não é mínimo'} (todos negativos)")

    titulo("3. VALIDAÇÃO NUMÉRICA (as três respostas precisam bater)")
    x_gd, y_gd, z_gd, iters = caixa_por_gradiente(V, p, q, z_max)
    x_sp, y_sp, z_sp = otimo_scipy(lambda x, y, z: custo_caixa(x, y, z, p, q), lambda x, y, z: x * y * z, V, 3, z_max)
    linhas = [("Fórmula (Lagrange/KKT)", (x, y, z), custo_caixa(x, y, z, p, q))]
    if mu == 0:
        linhas.append(("SymPy", S["dimensoes"], custo_caixa(*S["dimensoes"], p, q)))
    linhas += [(f"Descida do gradiente ({iters} it.)", (x_gd, y_gd, z_gd), custo_caixa(x_gd, y_gd, z_gd, p, q)),
               ("SciPy (SLSQP)", (x_sp, y_sp, z_sp), custo_caixa(x_sp, y_sp, z_sp, p, q))]
    tabela(["x", "y", "z"], linhas)

    if z_max:
        if mu > 0:
            c_livre = custo_caixa(*S["dimensoes"], p, q)
            print(f"\n  O ótimo livre teria z = {S['dimensoes'][2]:.2f} cm > {z_max:g} cm → limite ATIVO.")
            print(f"  Custo sobe de {c_livre:.2f} para {custo_caixa(x, y, z, p, q):.2f}. "
                  f"μ = {mu:.4f}: economia por cm a mais de prateleira.")
        else:
            print(f"\n  O limite z ≤ {z_max:g} cm está folgado (μ = 0): a resposta não muda.")

    if pasta or mostrar:
        titulo("4. GRÁFICOS")
        arq = Path(pasta) / "caixa_3d.png" if pasta else None
        grafico_caixa_3d((x, y, z), real, f"Caixa de custo mínimo — V = {V:g} cm³ (p = {p:g}, q = {q:g})", arq)
        print(f"  Figura salva em: {arq}" if arq else "  Abrindo a janela do gráfico...")
    if real:
        V_real = real[0] * real[1] * real[2]
        xo, yo, zo, _ = otimo_caixa(V_real, p, q, z_max)
        c_real, c_ot = custo_caixa(*real, p, q), custo_caixa(xo, yo, zo, p, q)
        titulo("5. CAIXA REAL × IDEAL")
        print(f"  Volume medido: {V_real:.1f} cm³")
        print(f"  Real:  {real[0]:.2f} × {real[1]:.2f} × {real[2]:.2f} cm → custo {c_real:.2f}")
        print(f"  Ótima: {xo:.2f} × {yo:.2f} × {zo:.2f} cm → custo {c_ot:.2f}")
        print(f"  A real gasta {100 * (c_real / c_ot - 1):.1f}% a mais que a ótima.")
    if mostrar:
        import matplotlib.pyplot as plt
        plt.show()


# =========================================================================== #
# 6. TESTES DE EXEMPLO
# =========================================================================== #

def rodar_testes():
    """Confere as afirmações que vão para o relatório. Cada linha mostra o que foi testado."""
    titulo("TESTES DE EXEMPLO")
    falhas = 0

    def checar(descricao, condicao, detalhe=""):
        nonlocal falhas
        falhas += not condicao
        print(f"  [{'OK' if condicao else 'FALHOU'}] {descricao}" + (f"\n         {detalhe}" if detalhe else ""))

    r, h, lam = otimo_lata(350, 1, 1)
    checar("Figura 1 da proposta: lata de 350 ml com preços iguais",
           abs(r - 3.82) < 5e-3 and abs(h - 7.64) < 5e-3 and abs(custo_lata(r, h, 1, 1) - 275) < 0.5,
           f"r = {r:.2f} cm, h = {h:.2f} cm, material = {custo_lata(r, h, 1, 1):.1f} cm²")

    razoes = [otimo_lata(500, 1, k)[1] / (2 * otimo_lata(500, 1, k)[0]) for k in (0.5, 1, 2, 3)]
    checar("Altura/diâmetro ótimo = b/a  (b/a = 0,5 · 1 · 2 · 3)",
           all(abs(rz - k) < 1e-12 for rz, k in zip(razoes, (0.5, 1, 2, 3))),
           "h/d = " + " · ".join(f"{rz:.3f}" for rz in razoes))

    x, y, z, _ = otimo_caixa(1000, 1, 1)
    checar("Caixa de 1 litro com preços iguais é um cubo", max(abs(v - 10) for v in (x, y, z)) < 1e-9,
           f"{x:.3f} × {y:.3f} × {z:.3f} cm")

    S = analise_simbolica("lata", 350, 1.3, 2.1)
    checar("SymPy reproduz a fórmula, confirma Schwarz e classifica como mínimo",
           S["schwarz"] and S["minimo"] and abs(S["dimensoes"][0] - otimo_lata(350, 1.3, 2.1)[0]) < 1e-12)

    pior = 0.0
    for V in (0.5, 350, 1e6):
        for a in (0.1, 1, 10):
            for b in (0.1, 1, 10):
                ref = otimo_lata(V, a, b)[:2]
                gd = lata_por_gradiente(V, a, b)[:2]
                sc = otimo_scipy(lambda r, h: custo_lata(r, h, a, b), lambda r, h: math.pi * r**2 * h, V, 2)
                pior = max(pior, *(abs(m - n) / n for m, n in zip((*gd, *sc), (*ref, *ref))))
    checar("Lata: fórmula = gradiente = SciPy em 27 combinações de volume e preço",
           pior < 1e-5, f"maior erro relativo: {pior:.1e}")

    pior = 0.0
    for V in (0.5, 1000, 1e6):
        for p in (0.1, 1, 10):
            for q in (0.1, 1, 10):
                for zm in (None, 0.5 * (p / q) * (q * V / p) ** (1 / 3)):      # sem limite e com limite ativo
                    ref = otimo_caixa(V, p, q, zm)[:3]
                    gd = caixa_por_gradiente(V, p, q, zm)[:3]
                    sc = otimo_scipy(lambda x, y, z: custo_caixa(x, y, z, p, q), lambda x, y, z: x * y * z, V, 3, zm)
                    pior = max(pior, *(abs(m - n) / n for m, n in zip((*gd, *sc), (*ref, *ref))))
    checar("Caixa: fórmula = gradiente = SciPy em 54 combinações (com e sem prateleira)",
           pior < 1e-5, f"maior erro relativo: {pior:.1e}")

    C = lambda V: custo_lata(*otimo_lata(V, 1, 2)[:2], 1, 2)
    derivada = (C(350.001) - C(349.999)) / 0.002
    lam = otimo_lata(350, 1, 2)[2]
    checar("λ é a derivada do custo mínimo em relação ao volume (λ = dC*/dV)",
           abs(lam - derivada) / lam < 1e-6, f"λ = {lam:.6f}   dC*/dV = {derivada:.6f}")

    Cz = lambda zm: custo_caixa(*otimo_caixa(1000, 1, 1, zm)[:3], 1, 1)
    mu = otimo_caixa(1000, 1, 1, 6)[3]
    derivada = -(Cz(6.0001) - Cz(5.9999)) / 0.0002
    checar("Prateleira de 6 cm: μ > 0 e μ = −dC*/dz_max", mu > 0 and abs(mu - derivada) / mu < 1e-6,
           f"μ = {mu:.4f}   −dC*/dz_max = {derivada:.4f}")

    print(f"\n  Resultado: {'todos os testes passaram' if falhas == 0 else f'{falhas} teste(s) falharam'}.")
    return falhas


# =========================================================================== #
# INTERFACE (modo interativo e linha de comando)
# =========================================================================== #

def ler_numero(pergunta, padrao=None, opcional=False):
    sufixo = f" [{padrao:g}]" if padrao is not None else (" [Enter para pular]" if opcional else "")
    while True:
        texto = input(f"  {pergunta}{sufixo}: ").strip().replace(",", ".")   # aceita vírgula decimal
        if not texto and (padrao is not None or opcional):
            return padrao
        try:
            if float(texto) > 0:
                return float(texto)
        except ValueError:
            pass
        print("    → digite um número positivo (ex.: 350 ou 2,5)")


def modo_interativo():
    print(f"{LINHA}\n  EMBALAGEM DE CUSTO MÍNIMO — MATA95\n{LINHA}")
    while True:
        opcao = input("\n  [1] Lata   [2] Caixa   [3] Testes   [0] Sair\n  Opção: ").strip()
        if opcao == "1":
            V = ler_numero("Volume (ml)")
            a = ler_numero("Preço por cm² da LATERAL (a)", 1.0)
            b = ler_numero("Preço por cm² das TAMPAS (b)", 1.0)
            d = ler_numero("Diâmetro de uma lata real (cm)", opcional=True)
            real = (d, ler_numero("Altura da lata real (cm)")) if d else None
            relatorio_lata(V, a, b, real, pasta="figuras", mostrar=True)
        elif opcao == "2":
            V = ler_numero("Volume (ml)")
            p = ler_numero("Preço por cm² do FUNDO e TAMPA (p)", 1.0)
            q = ler_numero("Preço por cm² das LATERAIS (q)", 1.0)
            zm = ler_numero("Altura máxima da prateleira (cm)", opcional=True)
            x = ler_numero("Comprimento de uma caixa real (cm)", opcional=True)
            real = (x, ler_numero("Largura (cm)"), ler_numero("Altura (cm)")) if x else None
            relatorio_caixa(V, p, q, zm, real, pasta="figuras", mostrar=True)
        elif opcao == "3":
            rodar_testes()
        elif opcao == "0":
            return


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # evita erro com λ, ∇, ∛ no Windows

    ap = argparse.ArgumentParser(description="Embalagem de custo mínimo (lata e caixa)")
    sub = ap.add_subparsers(dest="comando")
    lata = sub.add_parser("lata", help="otimiza uma lata cilíndrica")
    lata.add_argument("--volume", type=float, required=True, help="volume em ml (= cm³)")
    lata.add_argument("--preco-lateral", type=float, default=1.0, help="a: preço por cm² da lateral")
    lata.add_argument("--preco-tampas", type=float, default=1.0, help="b: preço por cm² das tampas")
    lata.add_argument("--real", type=float, nargs=2, metavar=("DIAMETRO", "ALTURA"), help="lata medida, em cm")
    caixa = sub.add_parser("caixa", help="otimiza uma caixa retangular")
    caixa.add_argument("--volume", type=float, required=True, help="volume em ml (= cm³)")
    caixa.add_argument("--preco-fundo", type=float, default=1.0, help="p: preço por cm² do fundo e da tampa")
    caixa.add_argument("--preco-laterais", type=float, default=1.0, help="q: preço por cm² das laterais")
    caixa.add_argument("--altura-max", type=float, help="altura máxima da prateleira, em cm")
    caixa.add_argument("--real", type=float, nargs=3, metavar=("X", "Y", "Z"), help="caixa medida, em cm")
    for s in (lata, caixa):
        s.add_argument("--figuras", help="pasta onde salvar os gráficos (PNG)")
        s.add_argument("--mostrar", action="store_true", help="abre os gráficos em janelas")
    sub.add_parser("testes", help="roda os testes de exemplo")
    args = ap.parse_args()

    if args.comando and not getattr(args, "mostrar", False):
        matplotlib.use("Agg")                    # só salva arquivos, não abre janela

    if args.comando == "lata":
        relatorio_lata(args.volume, args.preco_lateral, args.preco_tampas, args.real, args.figuras, args.mostrar)
    elif args.comando == "caixa":
        relatorio_caixa(args.volume, args.preco_fundo, args.preco_laterais, args.altura_max,
                        tuple(args.real) if args.real else None, args.figuras, args.mostrar)
    elif args.comando == "testes":
        sys.exit(1 if rodar_testes() else 0)
    else:
        modo_interativo()


if __name__ == "__main__":
    main()
