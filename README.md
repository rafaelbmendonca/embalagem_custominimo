# Embalagem de Custo Mínimo — MATA95 (Complemento de Cálculo)

Programa do trabalho em grupo: dado um volume e o preço de cada parte do material,
encontra a lata e a caixa mais baratas, prova que é mínimo, confere por métodos
numéricos independentes e compara com embalagens reais.

## Como rodar

```bash
pip install -r requirements.txt

python main.py                         # modo interativo (pergunta tudo)
python main.py lata  --volume 350 --preco-tampas 2 --figuras figuras/
python main.py lata  --volume 350 --real-diametro 6.6 --real-altura 12.2 --figuras figuras/
python main.py caixa --volume 1000 --preco-fundo 2 --altura-max 12 --real 12 8 10.5 --figuras figuras/
python main.py csv   dados/embalagens.csv

python -m pytest -q                    # 98 testes de conferência
```

`--mostrar` abre os gráficos em janelas; `--figuras PASTA` salva os PNG para o relatório.

## Estrutura (um arquivo por etapa da metodologia)

| Arquivo | Etapa da proposta | O que faz |
|---|---|---|
| `modelos.py` | 1. Modelagem | Custos, restrições, gradientes, versões reduzidas e fórmulas fechadas (inclui KKT para `z ≤ z_max`) |
| `simbolico.py` | 2. Solução exata | Lagrange com SymPy usando letras, confere com a proposta, Schwarz, 2ª derivada e Hessiana orlada |
| `numerico.py` | 3. Validação numérica | Descida do gradiente própria (Armijo) e SciPy SLSQP (adimensional, multi-start); tabela comparativa |
| `visualizacao.py` | 4. Visualização | Curvas de nível com ∇C ∥ ∇g, caixa 3D, sensibilidade h/d × b/a |
| `comparacao.py` | 5. Dados reais | Real × ideal com o mesmo volume, preço implícito, leitura de CSV |
| `main.py` | 7. Entrega | Terminal interativo e linha de comando |
| `tests/` | 3.3 Conferência | Os três métodos concordam em 81 combinações de volume/preço, λ = dC*/dV, μ = −dC*/dz_max |

## Planilha das embalagens medidas (`dados/modelo_embalagens.csv`)

```
nome,tipo,volume_rotulo_ml,medida1,medida2,medida3,preco1,preco2
```

- **lata**: `medida1` = diâmetro, `medida2` = altura (cm); `preco1` = a (lateral), `preco2` = b (tampas)
- **caixa**: `medida1..3` = comprimento, largura, altura (cm); `preco1` = p (fundo/tampa), `preco2` = q (laterais)
- Preço vazio vale 1 (custo = área em cm²). Vírgula decimal é aceita se o campo estiver entre aspas.

## Gerar o executável

Use um ambiente virtual limpo. Num Python "do sistema" o PyInstaller pode empacotar
um `setuptools` antigo e o executável quebra ao abrir (erro de `platformdirs`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt pyinstaller
pyinstaller --onefile --name EmbalagemCustoMinimo main.py
# o executável fica em dist/
```

O PyInstaller não faz compilação cruzada: para ter um `.exe`, rode esses comandos no Windows.

## Decisões técnicas que valem citar no relatório

- **Resolver com letras antes dos números.** O SymPy resolve o sistema de Lagrange com
  a, b, V simbólicos e prova `simplify(fórmula_sympy − fórmula_proposta) == 0`.
- **Duas provas de mínimo na lata.** C''(r) = 4aV/r³ + 4πb > 0 para todo r > 0 (convexa,
  então o mínimo é global) e det da Hessiana orlada < 0.
- **"Converged" de biblioteca não é prova.** O SLSQP partindo de um ponto inviável parava
  23% longe do ótimo com tampa 10× mais barata e dizia "sucesso". A correção foi trabalhar em
  variáveis adimensionais (u = dimensão/∛V) e partir de vários pontos viáveis.
- **Limite do ponto flutuante.** Perto do mínimo, C(x+Δ) − C(x) ≈ ½C''Δ²; com Δ/x ~ 10⁻⁸ isso
  some na precisão do float de 64 bits. A descida do gradiente para por estagnação em vez de
  girar até o limite de iterações.
- **Prateleira (KKT).** Primeiro o interior, depois a fronteira z = z_max, como nos exercícios
  de extremos em região fechada. O multiplicador μ é o "preço sombra": quanto o custo cai por
  cm a mais de altura permitida.
