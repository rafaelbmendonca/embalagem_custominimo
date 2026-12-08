"""
main.py — Ponto de entrada do programa (versão terminal).

Junta as etapas na ordem da metodologia e imprime um relatório legível:

    Modelo → Solução simbólica (Lagrange + 2ª derivada) → Validação numérica
    → Gráficos → Comparação com a embalagem real.

Dois modos de uso:

  • Interativo (duplo clique no executável, ou `python main.py`):
    o programa pergunta tudo.

  • Linha de comando (bom para gerar as figuras do relatório de uma vez):
      python main.py lata  --volume 350 --preco-lateral 1 --preco-tampas 2
      python main.py lata  --volume 350 --real-diametro 6.6 --real-altura 12.2
      python main.py caixa --volume 1000 --preco-fundo 2 --preco-laterais 1 --altura-max 8
      python main.py csv   dados/embalagens.csv
    Acrescente --figuras PASTA para salvar os PNG e --mostrar para abrir as janelas.

Arquitetura: este arquivo NÃO faz conta nenhuma. Ele só lê entradas, chama
os módulos e formata a saída. Assim, quando a interface Tkinter vier, ela
reaproveita exatamente as mesmas funções (executar_lata/executar_caixa).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

LINHA = "=" * 78


def _titulo(texto: str) -> None:
    print(f"\n{LINHA}\n{texto}\n{LINHA}")


def _expr(e) -> str:
    """Escreve uma expressão SymPy de forma legível: pi → π, ** → ^, * → ·."""
    import sympy as sp
    return sp.sstr(e).replace("**", "^").replace("*", "·").replace("pi", "π")


def _formula_cubica(sol: dict, var: str, outra: str) -> list[str]:
    """Mostra a solução no formato da proposta, usando um truque de leitura.

    O SymPy devolve algo como r = 2^(2/3)·V^(1/3)·a^(1/3)/(2·π^(1/3)·b^(1/3)),
    que é correto mas ilegível. Elevando ao cubo, as potências 1/3 somem:
    r³ = a·V/(2·π·b). E a outra dimensão fica mais clara como múltiplo da
    primeira: h/r = 2·b/a. É o mesmo truque que se usa na prova para
    "limpar" uma resposta com raízes.
    """
    import sympy as sp
    cubo = sp.simplify(sol[var] ** 3)
    razao = sp.simplify(sol[outra] / sol[var])
    return [f"    {var} = ∛( {_expr(cubo)} )",
            f"    {outra} = ({_expr(razao)}) · {var}"]


# --------------------------------------------------------------------------- #
# Fluxos principais
# --------------------------------------------------------------------------- #


def executar_lata(volume: float, preco_lateral: float, preco_tampas: float,
                  real: tuple[float, float] | None = None,
                  pasta_figuras: Path | None = None, mostrar: bool = False) -> dict:
    """Roda todas as etapas para a lata. `real` = (diâmetro, altura) medidos, em cm."""
    import comparacao
    import modelos as m
    import numerico as num
    import simbolico as simb
    import visualizacao as vis

    params = m.ParametrosLata(volume, preco_lateral, preco_tampas)

    _titulo("1. MODELO — lata cilíndrica")
    print(f"  Custo:     C(r, h) = {preco_lateral:g}·2πrh + {preco_tampas:g}·2πr²")
    print(f"  Restrição: πr²h = {volume:g} cm³")

    _titulo("2. SOLUÇÃO EXATA — multiplicadores de Lagrange (SymPy)")
    sol_simb, rel = simb.resolver_lata_simbolico(params)
    print("  Fórmula geral (com letras):")
    print("\n".join(_formula_cubica(rel.solucao_geral, "r", "h")))
    print(f"  Confere com a proposta (r = ∛(aV/2πb), h = 2(b/a)r)? {'SIM' if rel.confere_com_proposta else 'NÃO'}")
    print(f"  Teorema de Schwarz (C_rh = C_hr)? {'ok' if rel.schwarz_ok else 'FALHOU'}")
    print(f"  Teste em 1 variável: C(r) = {_expr(rel.extras['C_reduzida'])}")
    print(f"     C''(r*) = {rel.extras['C_segunda_no_otimo']:.4f} > 0  → mínimo")
    print(f"  Hessiana orlada: det = {rel.menores_orlados[0]:.4g}  → {rel.classificacao}")
    print(f"  λ = {sol_simb.multiplicadores['lambda']:.6f}  "
          f"(≈ quanto o custo mínimo sobe por cm³ a mais de volume)")

    _titulo("3. VALIDAÇÃO NUMÉRICA")
    formula = m.otimo_lata_formula(params)
    sol_gd, res_gd = num.lata_descida_gradiente(params)
    sol_sp = num.lata_scipy(params)
    print(num.tabela_comparativa([formula, sol_simb, sol_gd, sol_sp], referencia=formula))
    print(f"\n  Descida do gradiente: {sol_gd.info['iteracoes']} iterações ({sol_gd.info['motivo']}).")
    r, h = formula.dimensoes["r"], formula.dimensoes["h"]
    print(f"  Proporção ótima: h/d = {h / (2 * r):.3f}  (= b/a = {preco_tampas / preco_lateral:.3f})")

    # A comparação é calculada antes dos gráficos (eles usam o volume da
    # lata real), mas impressa depois, para manter a ordem da metodologia.
    comp = comparacao.comparar_lata(*real, preco_lateral, preco_tampas, nome="lata medida") if real else None

    if pasta_figuras or mostrar:
        _titulo("4. GRÁFICOS")
        pasta = pasta_figuras or Path(".")
        # Curvas de nível só fazem sentido para o MESMO volume da real;
        # se houver real, o mapa é desenhado para o volume dela.
        p_graf, ot_graf, trajetoria = params, formula, [float(v[0]) for v in res_gd.trajetoria]
        if comp:
            p_graf = m.ParametrosLata(comp.volume_geometrico, preco_lateral, preco_tampas)
            ot_graf, trajetoria = m.otimo_lata_formula(p_graf), None
        vis.grafico_curvas_nivel_lata(p_graf, ot_graf, trajetoria_r=trajetoria,
                                      real=(real[0] / 2, real[1]) if real else None,
                                      caminho=pasta_figuras and pasta / "lata_curvas_nivel.png")
        vis.grafico_sensibilidade_lata(comp.razao_precos_implicita if comp else None,
                                       caminho=pasta_figuras and pasta / "lata_sensibilidade.png")
        print(f"  Figuras salvas em: {pasta_figuras.resolve()}" if pasta_figuras else "  Abrindo janelas...")

    if comp:
        _titulo("5. EMBALAGEM REAL × IDEAL")
        print(comp.resumo())

    if mostrar:
        import matplotlib.pyplot as plt
        plt.show()

    return {"formula": formula, "simbolico": sol_simb, "descida": sol_gd, "scipy": sol_sp, "real": comp}


def executar_caixa(volume: float, preco_fundo: float, preco_laterais: float,
                   altura_max: float | None = None,
                   real: tuple[float, float, float] | None = None,
                   pasta_figuras: Path | None = None, mostrar: bool = False) -> dict:
    """Roda todas as etapas para a caixa. `real` = (x, y, z) medidos, em cm."""
    import comparacao
    import modelos as m
    import numerico as num
    import simbolico as simb
    import visualizacao as vis

    params = m.ParametrosCaixa(volume, preco_fundo, preco_laterais, altura_max)

    _titulo("1. MODELO — caixa retangular")
    print(f"  Custo:     C(x, y, z) = {preco_fundo:g}·2xy + {preco_laterais:g}·(2xz + 2yz)")
    print(f"  Restrição: xyz = {volume:g} cm³" + (f"   e   z ≤ {altura_max:g} cm" if altura_max else ""))

    _titulo("2. SOLUÇÃO EXATA — multiplicadores de Lagrange (SymPy)")
    sol_simb, rel = simb.resolver_caixa_simbolico(params)
    print("  Fórmula geral (com letras):")
    x_txt, z_txt = _formula_cubica(rel.solucao_geral, "x", "z")
    print(f"{x_txt}   (e y = x)\n{z_txt}")
    print(f"  Confere com a proposta (x = y = ∛(qV/p), z = (p/q)x)? {'SIM' if rel.confere_com_proposta else 'NÃO'}")
    print(f"  Teorema de Schwarz (derivadas mistas iguais)? {'ok' if rel.schwarz_ok else 'FALHOU'}")
    menores = ", ".join(f"{d:.4g}" for d in rel.menores_orlados)
    print(f"  Hessiana orlada 4×4: menores = [{menores}]  → {rel.classificacao}")
    print("     (com 1 restrição, mínimo ⇔ todos os menores testados NEGATIVOS)")

    _titulo("3. VALIDAÇÃO NUMÉRICA")
    formula = m.otimo_caixa_formula(params)
    sol_gd, _ = num.caixa_descida_gradiente(params)
    sol_sp = num.caixa_scipy(params)
    metodos = [formula, sol_gd, sol_sp]
    if not formula.info.get("restricao_altura_ativa"):
        metodos.insert(1, sol_simb)   # SymPy (sem limite) só entra na tabela se o limite não atuar
    print(num.tabela_comparativa(metodos, referencia=formula))
    print(f"\n  Descida do gradiente: {sol_gd.info['iteracoes']} iterações, região: {sol_gd.info['regiao']}.")

    if altura_max:
        if formula.info["restricao_altura_ativa"]:
            z_livre = formula.info["z_livre"]
            print(f"\n  O ótimo livre teria z = {z_livre:.2f} cm > {altura_max:g} cm: o limite é ATIVO.")
            print(f"  Custo livre: {sol_simb.custo:.2f}  →  com prateleira: {formula.custo:.2f} "
                  f"(+{100 * (formula.custo / sol_simb.custo - 1):.1f}%)")
            print(f"  μ = {formula.multiplicadores['mu']:.4f}: cada cm a mais de prateleira "
                  f"economizaria ≈ {formula.multiplicadores['mu']:.4f} de custo.")
        else:
            print(f"\n  O limite z ≤ {altura_max:g} cm está folgado (μ = 0): a resposta não muda.")

    if pasta_figuras or mostrar:
        _titulo("4. GRÁFICOS")
        vis.grafico_caixa_3d(params, formula, real=real,
                             caminho=pasta_figuras and pasta_figuras / "caixa_3d.png")
        print(f"  Figura salva em: {pasta_figuras.resolve()}" if pasta_figuras else "  Abrindo janela...")

    comp = None
    if real:
        _titulo("5. EMBALAGEM REAL × IDEAL")
        comp = comparacao.comparar_caixa(*real, preco_fundo, preco_laterais,
                                         nome="caixa medida", altura_maxima=altura_max)
        print(comp.resumo())

    if mostrar:
        import matplotlib.pyplot as plt
        plt.show()

    return {"formula": formula, "simbolico": sol_simb, "descida": sol_gd, "scipy": sol_sp, "real": comp}


def executar_csv(caminho: Path) -> None:
    import comparacao
    _titulo(f"5. EMBALAGENS REAIS × IDEAIS — {caminho.name}")
    resultados = comparacao.comparar_csv(caminho)
    print(comparacao.tabela_real_ideal(resultados))
    for c in resultados:
        print()
        print(c.resumo())


# --------------------------------------------------------------------------- #
# Modo interativo
# --------------------------------------------------------------------------- #


def _ler_numero(pergunta: str, padrao: float | None = None, opcional: bool = False) -> float | None:
    """Lê um número positivo do teclado, aceitando vírgula decimal. Repete até dar certo."""
    sufixo = f" [{padrao:g}]" if padrao is not None else (" [Enter para pular]" if opcional else "")
    while True:
        texto = input(f"  {pergunta}{sufixo}: ").strip().replace(",", ".")
        if not texto:
            if padrao is not None or opcional:
                return padrao
            print("    → valor obrigatório.")
            continue
        try:
            valor = float(texto)
            if valor > 0:
                return valor
        except ValueError:
            pass
        print("    → digite um número positivo (ex.: 350 ou 2,5).")


def modo_interativo() -> None:
    print(LINHA)
    print("  EMBALAGEM DE CUSTO MÍNIMO — MATA95 · Complemento de Cálculo")
    print(LINHA)
    while True:
        escolha = input("\n  [1] Lata  [2] Caixa  [3] Planilha CSV  [0] Sair\n  Opção: ").strip()
        try:
            if escolha == "1":
                V = _ler_numero("Volume (ml = cm³)")
                a = _ler_numero("Preço por cm² da LATERAL (a)", 1.0)
                b = _ler_numero("Preço por cm² das TAMPAS (b)", 1.0)
                d = _ler_numero("Diâmetro de uma lata real (cm)", opcional=True)
                hr = _ler_numero("Altura da lata real (cm)") if d else None
                executar_lata(V, a, b, real=(d, hr) if d else None,
                              pasta_figuras=Path("figuras"), mostrar=True)
            elif escolha == "2":
                V = _ler_numero("Volume (ml = cm³)")
                p = _ler_numero("Preço por cm² do FUNDO e da TAMPA (p)", 1.0)
                q = _ler_numero("Preço por cm² das LATERAIS (q)", 1.0)
                zm = _ler_numero("Altura máxima da prateleira (cm)", opcional=True)
                x = _ler_numero("Comprimento de uma caixa real (cm)", opcional=True)
                real = (x, _ler_numero("Largura (cm)"), _ler_numero("Altura (cm)")) if x else None
                executar_caixa(V, p, q, zm, real, pasta_figuras=Path("figuras"), mostrar=True)
            elif escolha == "3":
                executar_csv(Path(input("  Caminho do CSV: ").strip().strip('"')))
            elif escolha == "0":
                return
        except (ValueError, OSError) as erro:
            # Erro de entrada não deve fechar o executável na cara do usuário.
            print(f"\n  ERRO: {erro}")


# --------------------------------------------------------------------------- #
# Linha de comando
# --------------------------------------------------------------------------- #


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Embalagem de custo mínimo (lata e caixa).")
    sub = ap.add_subparsers(dest="comando")

    comum = argparse.ArgumentParser(add_help=False)
    comum.add_argument("--figuras", type=Path, help="pasta onde salvar os gráficos (PNG)")
    comum.add_argument("--mostrar", action="store_true", help="abrir os gráficos em janelas")

    pl = sub.add_parser("lata", parents=[comum])
    pl.add_argument("--volume", type=float, required=True)
    pl.add_argument("--preco-lateral", type=float, default=1.0)
    pl.add_argument("--preco-tampas", type=float, default=1.0)
    pl.add_argument("--real-diametro", type=float)
    pl.add_argument("--real-altura", type=float)

    pc = sub.add_parser("caixa", parents=[comum])
    pc.add_argument("--volume", type=float, required=True)
    pc.add_argument("--preco-fundo", type=float, default=1.0)
    pc.add_argument("--preco-laterais", type=float, default=1.0)
    pc.add_argument("--altura-max", type=float)
    pc.add_argument("--real", type=float, nargs=3, metavar=("X", "Y", "Z"))

    pv = sub.add_parser("csv")
    pv.add_argument("arquivo", type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    # Terminais do Windows nem sempre usam UTF-8; sem isso "λ", "∇" e "√"
    # podem derrubar o executável com UnicodeEncodeError.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _parser().parse_args(argv)

    # Sem janela pedida → backend "Agg" (só arquivos). Precisa vir ANTES de
    # qualquer import de matplotlib.pyplot, por isso os imports são tardios.
    interativo = args.comando is None
    if not interativo and not getattr(args, "mostrar", False):
        matplotlib.use("Agg")

    try:
        if interativo:
            modo_interativo()
        elif args.comando == "lata":
            if (args.real_diametro is None) != (args.real_altura is None):
                raise ValueError("informe --real-diametro e --real-altura juntos.")
            real = (args.real_diametro, args.real_altura) if args.real_diametro else None
            executar_lata(args.volume, args.preco_lateral, args.preco_tampas, real,
                          args.figuras, args.mostrar)
        elif args.comando == "caixa":
            executar_caixa(args.volume, args.preco_fundo, args.preco_laterais, args.altura_max,
                           tuple(args.real) if args.real else None, args.figuras, args.mostrar)
        elif args.comando == "csv":
            executar_csv(args.arquivo)
    except ValueError as erro:
        print(f"ERRO: {erro}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
