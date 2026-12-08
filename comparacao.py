"""
comparacao.py — Etapa 5 da metodologia: DADOS REAIS (real × ideal).

A pergunta "quanto material a embalagem real gasta a mais que a ideal?" só
é justa se as duas tiverem o MESMO volume. Por isso o roteiro é:

    1. Calcular o volume geométrico da embalagem medida (πr²h ou xyz).
    2. Resolver o problema de otimização PARA ESSE volume.
    3. Comparar os custos:  excesso = (C_real − C_ótimo) / C_ótimo.

Observação para o relatório: o volume geométrico (medidas externas) é maior
que o do rótulo — há espaço vazio no topo, a parede tem espessura, o fundo é
abaulado. Mostramos os dois, mas a comparação usa o geométrico, que é o que
o modelo descreve.

Também calculamos o "preço implícito" da lata: como h/d ótimo = b/a, a
proporção medida h/d diz qual razão de preços tornaria a lata real ótima.
Se der, por exemplo, b/a ≈ 1,8, e a tampa real custar mesmo ~1,8× a lateral,
o preço explica sozinho o formato; se não, outros fatores entram (Seção 7).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import modelos as m
from modelos import ParametrosCaixa, ParametrosLata


@dataclass
class ComparacaoReal:
    nome: str
    tipo: str                           # "lata" ou "caixa"
    volume_geometrico: float            # cm³
    volume_rotulo: float | None         # ml, se informado
    dimensoes_reais: dict[str, float]
    dimensoes_otimas: dict[str, float]
    custo_real: float
    custo_otimo: float
    razao_precos_implicita: float | None = None   # só lata: b/a que tornaria a real ótima

    @property
    def excesso_percentual(self) -> float:
        return 100 * (self.custo_real - self.custo_otimo) / self.custo_otimo

    def resumo(self) -> str:
        reais = ", ".join(f"{k} = {v:.2f}" for k, v in self.dimensoes_reais.items())
        otimas = ", ".join(f"{k} = {v:.2f}" for k, v in self.dimensoes_otimas.items())
        linhas = [
            f"[{self.tipo}] {self.nome}",
            f"  Volume geométrico: {self.volume_geometrico:.1f} cm³"
            + (f"  (rótulo: {self.volume_rotulo:g} ml)" if self.volume_rotulo else ""),
            f"  Real:   {reais} cm  → custo {self.custo_real:.2f}",
            f"  Ótima:  {otimas} cm  → custo {self.custo_otimo:.2f}",
            f"  A real gasta {self.excesso_percentual:.1f}% a mais que a ótima.",
        ]
        if self.razao_precos_implicita is not None:
            linhas.append(f"  Ela seria ótima se a tampa custasse {self.razao_precos_implicita:.2f}× "
                          f"o preço da lateral (h/d = {self.razao_precos_implicita:.2f}).")
        return "\n".join(linhas)


def comparar_lata(diametro: float, altura: float, preco_lateral: float = 1.0,
                  preco_tampas: float = 1.0, nome: str = "lata",
                  volume_rotulo: float | None = None) -> ComparacaoReal:
    """Compara uma lata medida (diâmetro e altura, em cm) com a ótima de mesmo volume.

    Recebemos o DIÂMETRO porque é o que se mede com régua/paquímetro;
    o raio é derivado (r = d/2) aqui, num único lugar, para evitar erro.
    """
    r_real = diametro / 2
    V = m.volume_lata(r_real, altura)
    params = ParametrosLata(V, preco_lateral, preco_tampas)
    otimo = m.otimo_lata_formula(params)
    return ComparacaoReal(
        nome=nome, tipo="lata", volume_geometrico=V, volume_rotulo=volume_rotulo,
        dimensoes_reais={"r": r_real, "h": altura},
        dimensoes_otimas=otimo.dimensoes,
        custo_real=m.custo_lata(r_real, altura, params),
        custo_otimo=otimo.custo,
        razao_precos_implicita=altura / diametro,
    )


def comparar_caixa(x: float, y: float, z: float, preco_fundo_tampa: float = 1.0,
                   preco_laterais: float = 1.0, nome: str = "caixa",
                   volume_rotulo: float | None = None,
                   altura_maxima: float | None = None) -> ComparacaoReal:
    """Compara uma caixa medida (x, y, z em cm; z = altura) com a ótima de mesmo volume.

    Se houver limite de prateleira, a ótima também o respeita — senão a
    comparação seria injusta com a caixa real, que precisa caber nela.
    """
    V = m.volume_caixa(x, y, z)
    params = ParametrosCaixa(V, preco_fundo_tampa, preco_laterais, altura_maxima)
    otimo = m.otimo_caixa_formula(params)
    return ComparacaoReal(
        nome=nome, tipo="caixa", volume_geometrico=V, volume_rotulo=volume_rotulo,
        dimensoes_reais={"x": x, "y": y, "z": z},
        dimensoes_otimas=otimo.dimensoes,
        custo_real=m.custo_caixa(x, y, z, params),
        custo_otimo=otimo.custo,
    )


# --------------------------------------------------------------------------- #
# Lote: planilha com as 5–10 embalagens medidas pelo grupo
# --------------------------------------------------------------------------- #
#
# Formato do CSV (separador vírgula, decimal com ponto, uma linha por embalagem):
#
#   nome,tipo,volume_rotulo_ml,medida1,medida2,medida3,preco1,preco2
#
#   lata : medida1 = diâmetro, medida2 = altura,  medida3 vazio;
#          preco1 = a (lateral), preco2 = b (tampas)
#   caixa: medida1 = x, medida2 = y, medida3 = z (altura);
#          preco1 = p (fundo/tampa), preco2 = q (laterais)
#   Preços vazios → 1 (custo = área).


def _num(texto: str | None, padrao: float | None = None) -> float | None:
    """Converte texto em float aceitando vírgula decimal (planilhas em pt-BR)."""
    if texto is None or not texto.strip():
        return padrao
    return float(texto.strip().replace(",", "."))


def comparar_csv(caminho: str | Path) -> list[ComparacaoReal]:
    resultados = []
    with open(caminho, newline="", encoding="utf-8-sig") as f:   # utf-8-sig: tolera BOM do Excel
        for n, linha in enumerate(csv.DictReader(f), start=2):
            try:
                tipo = linha["tipo"].strip().lower()
                p1, p2 = _num(linha.get("preco1"), 1.0), _num(linha.get("preco2"), 1.0)
                rot = _num(linha.get("volume_rotulo_ml"))
                if tipo == "lata":
                    resultados.append(comparar_lata(_num(linha["medida1"]), _num(linha["medida2"]),
                                                    p1, p2, linha["nome"], rot))
                elif tipo == "caixa":
                    resultados.append(comparar_caixa(_num(linha["medida1"]), _num(linha["medida2"]),
                                                     _num(linha["medida3"]), p1, p2, linha["nome"], rot))
                else:
                    raise ValueError(f"tipo desconhecido: {tipo!r}")
            except (KeyError, TypeError, ValueError) as erro:
                # Uma linha ruim não derruba a planilha inteira, mas avisamos ONDE está o erro.
                raise ValueError(f"{caminho}, linha {n}: {erro}") from erro
    return resultados


def tabela_real_ideal(resultados: list[ComparacaoReal]) -> str:
    """Tabela 'real × ideal' (resultado da Etapa 5)."""
    cab = f"{'Embalagem':<28}{'Tipo':<7}{'Vol. (cm³)':>11}{'Custo real':>12}{'Custo ótimo':>13}{'Excesso':>9}"
    linhas = [cab, "-" * len(cab)]
    for c in resultados:
        linhas.append(f"{c.nome[:27]:<28}{c.tipo:<7}{c.volume_geometrico:>11.1f}"
                      f"{c.custo_real:>12.2f}{c.custo_otimo:>13.2f}{c.excesso_percentual:>8.1f}%")
    return "\n".join(linhas)
