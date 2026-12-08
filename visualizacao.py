"""
visualizacao.py — Etapa 4 da metodologia: GRÁFICOS.

Três figuras, cada uma ligada a uma pergunta do trabalho:

  1. Curvas de nível da lata + restrição + gradientes paralelos
     → "a ideia geométrica de Lagrange" (Seção 3.4, Figura 1 da proposta).
       Também desenha o caminho da descida do gradiente sobre a restrição.
  2. Caixa ótima em 3D (e, se houver, a caixa real ao lado)
     → "qual o comprimento, a largura e a altura da caixa mais barata?"
  3. Sensibilidade: proporção altura/diâmetro × razão de preços b/a
     → "como o formato ideal muda quando a tampa fica mais cara?"

Todas as funções DEVOLVEM a figura (e salvam se receberem um caminho).
Quem decide se mostra na tela é o main.py; assim este módulo também funciona
em servidor/testes sem janela gráfica.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import modelos as m
from modelos import ParametrosCaixa, ParametrosLata, Solucao

COR_RESTRICAO = "#c2410c"   # laranja, como na proposta
COR_OTIMO = "#1d4ed8"       # azul
COR_REAL = "#6b7280"        # cinza


def _salvar(fig, caminho: str | Path | None) -> None:
    if caminho:
        Path(caminho).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(caminho, dpi=160, bbox_inches="tight")


# --------------------------------------------------------------------------- #
# 1) Curvas de nível da lata
# --------------------------------------------------------------------------- #


def grafico_curvas_nivel_lata(params: ParametrosLata, otimo: Solucao,
                              trajetoria_r: list[float] | None = None,
                              real: tuple[float, float] | None = None,
                              caminho: str | Path | None = None):
    """Mapa de curvas de nível de C(r, h) com a restrição πr²h = V por cima.

    Leitura geométrica (para a apresentação):
      - cada linha cinza é um conjunto {C(r, h) = k}: latas de MESMO custo;
      - a curva laranja é {πr²h = V}: latas de MESMO volume;
      - andando pela laranja o custo sobe e desce; no ótimo ela apenas
        TANGENCIA uma curva de nível. Tangência ⇔ normais paralelas ⇔
        ∇C = λ∇g. As duas setas azuis mostram exatamente isso.
    """
    r_ot, h_ot = otimo.dimensoes["r"], otimo.dimensoes["h"]

    # Janela proporcional ao ótimo: funciona para 350 ml ou 20 litros.
    R, H = np.meshgrid(np.linspace(0.35 * r_ot, 2.2 * r_ot, 400),
                       np.linspace(0.12 * h_ot, 3.4 * h_ot, 400))
    C = (params.preco_lateral * 2 * np.pi * R * H
         + params.preco_tampas * 2 * np.pi * R**2)          # vetorizado (NumPy)

    fig, ax = plt.subplots(figsize=(8, 5.6))
    niveis = otimo.custo * np.array([0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 2.9])
    cs = ax.contour(R, H, C, levels=niveis, colors="0.55", linewidths=0.9)
    ax.clabel(cs, fmt=lambda v: f"{v:.0f}", fontsize=8)

    # Restrição: h = V/(πr²), cortada na janela do gráfico.
    rr = np.linspace(R.min(), R.max(), 600)
    hh = params.volume / (np.pi * rr**2)
    dentro = hh <= H.max()
    ax.plot(rr[dentro], hh[dentro], color=COR_RESTRICAO, lw=2.4,
            label=f"Restrição: volume = {params.volume:g} cm³")

    # Gradientes no ótimo, normalizados para o mesmo comprimento na tela.
    escala = 0.28 * (R.max() - R.min())
    for vetor, estilo, nome in (
        (m.gradiente_custo_lata(r_ot, h_ot, params), "-", "∇C"),
        (m.gradiente_volume_lata(r_ot, h_ot), "--", "∇g"),
    ):
        v = np.array(vetor) / np.linalg.norm(vetor) * escala
        ax.annotate("", xy=(r_ot + v[0], h_ot + v[1]), xytext=(r_ot, h_ot),
                    arrowprops=dict(arrowstyle="->", color=COR_OTIMO, lw=1.6, ls=estilo))
    ax.text(r_ot + escala * 1.02, h_ot, "∇C ∥ ∇g", color=COR_OTIMO, fontsize=9, va="center")

    if trajetoria_r:
        # Só os pontos, sem ligar com retas: cada iterado está SOBRE a restrição
        # (h vem de h = V/πr²), e uma reta entre dois deles sairia da curva.
        # A cor vai do claro (início) ao escuro (fim) para mostrar a ordem; dá
        # para ver o "vai e volta" em torno do ótimo, típico do passo adaptativo.
        tr = np.array(trajetoria_r)
        ax.scatter(tr, params.volume / (np.pi * tr**2), c=np.arange(len(tr)), cmap="Greens",
                   vmin=-3, s=22, edgecolors="#166534", linewidths=0.5, zorder=3,
                   label=f"Descida do gradiente ({len(tr) - 1} passos)")

    ax.plot(r_ot, h_ot, "o", ms=9, color=COR_OTIMO,
            label=f"Ótimo: r ≈ {r_ot:.2f} cm, h ≈ {h_ot:.2f} cm")

    if real:
        ax.plot(*real, "s", ms=8, color=COR_REAL, label=f"Real: r = {real[0]:.2f}, h = {real[1]:.2f}")

    ax.set(xlabel="raio r (cm)", ylabel="altura h (cm)",
           title=f"Curvas de nível do custo — lata de {params.volume:g} cm³ "
                 f"(a = {params.preco_lateral:g}, b = {params.preco_tampas:g})",
           xlim=(R.min(), R.max()), ylim=(H.min(), H.max()))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    _salvar(fig, caminho)
    return fig


# --------------------------------------------------------------------------- #
# 2) Caixa em 3D
# --------------------------------------------------------------------------- #


def _faces_caixa(x: float, y: float, z: float, origem=(0.0, 0.0, 0.0)):
    """As 6 faces de um paralelepípedo, como listas de vértices."""
    ox, oy, oz = origem
    v = np.array([[ox + i * x, oy + j * y, oz + k * z]
                  for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    # Índices dos vértices de cada face (fundo, topo, 4 laterais).
    idx = [(0, 2, 6, 4), (1, 3, 7, 5), (0, 1, 5, 4), (2, 3, 7, 6), (0, 1, 3, 2), (4, 5, 7, 6)]
    return [v[list(f)] for f in idx]


def grafico_caixa_3d(params: ParametrosCaixa, otimo: Solucao,
                     real: tuple[float, float, float] | None = None,
                     caminho: str | Path | None = None):
    """Desenha a caixa ótima (azul) e, opcionalmente, a real (cinza) ao lado."""
    x, y, z = (otimo.dimensoes[k] for k in "xyz")
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")

    caixas = [((x, y, z), (0, 0, 0), COR_OTIMO, "Ótima")]
    if real:
        caixas.append((real, (x * 1.35, 0, 0), COR_REAL, "Real"))

    for (dx, dy, dz), origem, cor, nome in caixas:
        ax.add_collection3d(Poly3DCollection(_faces_caixa(dx, dy, dz, origem),
                                             facecolor=cor, edgecolor="k", alpha=0.35, lw=0.8))

    lado = max(max(c[0]) + c[1][0] for c in caixas)
    # Legenda em coordenadas 2D da figura: texto 3D sempre acaba em cima de
    # alguma aresta dependendo do ângulo de visão.
    for i, ((dx, dy, dz), _, cor, nome) in enumerate(caixas):
        ax.text2D(0.02, 0.95 - 0.06 * i, f"■ {nome}: {dx:.2f} × {dy:.2f} × {dz:.2f} cm",
                  transform=ax.transAxes, color=cor, fontsize=10, fontweight="bold")

    ax.set(xlim=(0, lado), ylim=(0, lado), zlim=(0, lado),
           xlabel="x (cm)", ylabel="y (cm)", zlabel="z (cm)",
           title=f"Caixa de custo mínimo — V = {params.volume:g} cm³ "
                 f"(p = {params.preco_fundo_tampa:g}, q = {params.preco_laterais:g})")
    ax.set_box_aspect((1, 1, 1))   # sem isso o matplotlib distorce e o cubo não parece cubo
    _salvar(fig, caminho)
    return fig


# --------------------------------------------------------------------------- #
# 3) Sensibilidade ao preço da tampa
# --------------------------------------------------------------------------- #


def grafico_sensibilidade_lata(razao_real: float | None = None,
                               caminho: str | Path | None = None):
    """Proporção ótima h/d em função de b/a.

    Da solução de Lagrange: h = 2(b/a)·r  ⇒  h/d = h/(2r) = b/a.
    Ou seja, a proporção ótima é IGUAL à razão de preços — uma reta pela
    origem, independente do volume! Se informarmos a proporção h/d de uma
    lata real, a reta diz qual razão de preços a tornaria ótima
    ("preço implícito"), que é a pergunta da Seção 7 da proposta.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    k = np.linspace(0.25, 4, 200)
    ax.plot(k, k, color=COR_OTIMO, lw=2, label="Ótimo: h/d = b/a")
    ax.axhline(1, color="0.7", ls=":", lw=1)
    ax.annotate("preços iguais → h = d", (1, 1), (1.4, 0.55),
                arrowprops=dict(arrowstyle="->", color="0.4"), fontsize=9)
    if razao_real:
        ax.axhline(razao_real, color=COR_REAL, ls="--", lw=1.2,
                   label=f"Lata real: h/d = {razao_real:.2f}")
        ax.plot(razao_real, razao_real, "s", color=COR_REAL)
        ax.annotate(f"seria ótima se a tampa custasse\n{razao_real:.2f}× o preço da lateral",
                    (razao_real, razao_real), (razao_real + 0.25, razao_real - 0.9), fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=COR_REAL))
    ax.set(xlabel="b/a  (preço da tampa ÷ preço da lateral)", ylabel="altura ÷ diâmetro",
           title="Como o formato ideal da lata muda com o preço da tampa")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    _salvar(fig, caminho)
    return fig
