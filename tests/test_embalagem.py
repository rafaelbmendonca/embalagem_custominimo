"""
Testes automáticos — a "Conferência numérica" da Seção 3.3, em forma de código.

Rodar:  python -m pytest -q   (dentro da pasta do projeto)

Cada teste verifica uma afirmação que vai estar no relatório. Se alguém do
grupo mexer numa fórmula e quebrar a matemática, o teste acusa na hora.
"""

import itertools
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import comparacao  # noqa: E402
import modelos as m  # noqa: E402
import numerico as num  # noqa: E402
import simbolico as simb  # noqa: E402

TOL_EXATA = 1e-12      # fórmula × SymPy: devem ser praticamente idênticos
TOL_NUMERICA = 1e-5    # métodos iterativos: 5 casas significativas


# ------------------------------- Lata ------------------------------------- #

def test_figura_1_da_proposta():
    """350 ml, preços iguais: r ≈ 3,82 cm, h ≈ 7,64 cm, ≈ 275 cm² (Figura 1)."""
    s = m.otimo_lata_formula(m.ParametrosLata(350))
    assert s.dimensoes["r"] == pytest.approx(3.82, abs=5e-3)
    assert s.dimensoes["h"] == pytest.approx(7.64, abs=5e-3)
    assert s.custo == pytest.approx(275, abs=0.5)


@pytest.mark.parametrize("b_sobre_a", [0.5, 1, 2, 3])
def test_proporcao_h_sobre_d_igual_a_razao_de_precos(b_sobre_a):
    """h/d = b/a. Preços iguais → altura = diâmetro; tampa 2× → h = 4r."""
    s = m.otimo_lata_formula(m.ParametrosLata(500, 1, b_sobre_a))
    assert s.dimensoes["h"] / (2 * s.dimensoes["r"]) == pytest.approx(b_sobre_a)


def test_lata_sympy_confere_formula_e_classifica_minimo():
    p = m.ParametrosLata(350, 1.3, 2.1)
    sol, rel = simb.resolver_lata_simbolico(p)
    ref = m.otimo_lata_formula(p)
    assert rel.confere_com_proposta and rel.schwarz_ok
    assert num.erro_relativo_maximo(sol, ref) < TOL_EXATA
    assert sol.multiplicadores["lambda"] == pytest.approx(ref.multiplicadores["lambda"])
    assert rel.extras["C_segunda_no_otimo"] > 0
    assert rel.classificacao.startswith("mínimo")


@pytest.mark.parametrize("V,a,b", list(itertools.product([0.5, 350, 1e6], [0.1, 1, 10], [0.1, 1, 10])))
def test_lata_tres_metodos_concordam(V, a, b):
    p = m.ParametrosLata(V, a, b)
    ref = m.otimo_lata_formula(p)
    gd, _ = num.lata_descida_gradiente(p)
    sp = num.lata_scipy(p)
    assert gd.info["convergiu"]
    assert num.erro_relativo_maximo(gd, ref) < TOL_NUMERICA
    assert num.erro_relativo_maximo(sp, ref) < TOL_NUMERICA


def test_lambda_e_derivada_do_custo_minimo_em_relacao_ao_volume():
    """Interpretação de λ: λ = dC*/dV (conferido por diferença finita central)."""
    a, b, V, dV = 1.0, 2.0, 350.0, 1e-3
    C = lambda vol: m.otimo_lata_formula(m.ParametrosLata(vol, a, b)).custo
    derivada = (C(V + dV) - C(V - dV)) / (2 * dV)
    lam = m.otimo_lata_formula(m.ParametrosLata(V, a, b)).multiplicadores["lambda"]
    assert lam == pytest.approx(derivada, rel=1e-6)


# ------------------------------- Caixa ------------------------------------ #

def test_caixa_precos_iguais_e_cubo():
    s = m.otimo_caixa_formula(m.ParametrosCaixa(1000))
    for k in "xyz":
        assert s.dimensoes[k] == pytest.approx(10)


def test_caixa_sympy_confere_formula_e_hessiana_orlada():
    p = m.ParametrosCaixa(750, 2.5, 1.2)
    sol, rel = simb.resolver_caixa_simbolico(p)
    assert rel.confere_com_proposta and rel.schwarz_ok
    assert num.erro_relativo_maximo(sol, m.otimo_caixa_formula(p)) < TOL_EXATA
    assert all(d < 0 for d in rel.menores_orlados)   # 1 restrição → mínimo ⇔ menores negativos
    assert rel.classificacao.startswith("mínimo")


@pytest.mark.parametrize("V,P,Q,fator_zmax",
                         list(itertools.product([0.5, 1000, 1e6], [0.1, 1, 10], [0.1, 1, 10], [None, 0.5])))
def test_caixa_tres_metodos_concordam(V, P, Q, fator_zmax):
    z_livre = (P / Q) * (Q * V / P) ** (1 / 3)
    zmax = None if fator_zmax is None else fator_zmax * z_livre
    p = m.ParametrosCaixa(V, P, Q, zmax)
    ref = m.otimo_caixa_formula(p)
    gd, _ = num.caixa_descida_gradiente(p)
    sp = num.caixa_scipy(p)
    assert num.erro_relativo_maximo(gd, ref) < TOL_NUMERICA
    assert num.erro_relativo_maximo(sp, ref) < TOL_NUMERICA


def test_caixa_com_prateleira_kkt():
    """Limite ativo: custo sobe, z = z_max, x = y = √(V/z_max), μ > 0 e μ = −dC/dz_max."""
    livre = m.otimo_caixa_formula(m.ParametrosCaixa(1000))
    p = m.ParametrosCaixa(1000, altura_maxima=6)
    s = m.otimo_caixa_formula(p)
    assert s.info["restricao_altura_ativa"]
    assert s.dimensoes["z"] == 6 and s.dimensoes["x"] == pytest.approx(math.sqrt(1000 / 6))
    assert s.custo > livre.custo
    mu = s.multiplicadores["mu"]
    dz = 1e-4
    custo = lambda zm: m.otimo_caixa_formula(m.ParametrosCaixa(1000, altura_maxima=zm)).custo
    assert mu > 0
    assert mu == pytest.approx(-(custo(6 + dz) - custo(6 - dz)) / (2 * dz), rel=1e-6)


def test_caixa_prateleira_folgada_nao_muda_nada():
    s = m.otimo_caixa_formula(m.ParametrosCaixa(1000, altura_maxima=50))
    assert not s.info["restricao_altura_ativa"] and s.multiplicadores["mu"] == 0


# ----------------------------- Real × ideal -------------------------------- #

def test_embalagem_otima_tem_excesso_zero_e_qualquer_outra_positivo():
    ot = m.otimo_lata_formula(m.ParametrosLata(350))
    c = comparacao.comparar_lata(2 * ot.dimensoes["r"], ot.dimensoes["h"])
    assert c.excesso_percentual == pytest.approx(0, abs=1e-9)
    assert comparacao.comparar_lata(6.6, 12.2).excesso_percentual > 0
    assert comparacao.comparar_caixa(12, 8, 10.5).excesso_percentual > 0


def test_csv(tmp_path):
    arq = tmp_path / "emb.csv"
    arq.write_text("nome,tipo,volume_rotulo_ml,medida1,medida2,medida3,preco1,preco2\n"
                   "Lata A,lata,350,\"6,6\",12.2,,,\n"
                   "Caixa B,caixa,1000,10,10,10,,\n", encoding="utf-8")
    res = comparacao.comparar_csv(arq)
    assert [r.tipo for r in res] == ["lata", "caixa"]
    assert res[1].excesso_percentual == pytest.approx(0, abs=1e-9)   # cubo com preços iguais


@pytest.mark.parametrize("ruim", [0, -1, float("nan"), float("inf")])
def test_parametros_invalidos_sao_rejeitados(ruim):
    with pytest.raises(ValueError):
        m.ParametrosLata(ruim)
    with pytest.raises(ValueError):
        m.ParametrosCaixa(1000, preco_laterais=ruim)
