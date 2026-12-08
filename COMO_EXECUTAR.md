# Embalagem de Custo Mínimo — como executar

**MATA95 · Complemento de Cálculo**

O programa calcula as medidas da **lata** e da **caixa** que gastam menos material para um volume dado. Depois confere a resposta por três métodos diferentes, desenha os gráficos e compara com embalagens reais.

Tudo está em um único arquivo: **`embalagem_custo_minimo.py`**.

---

## 1. Antes de começar (só na primeira vez)

Você precisa do **Python 3.10 ou mais novo**. Para conferir, abra o terminal (no Windows, o *Prompt de Comando* ou o *PowerShell*) e digite:

```bash
python --version
```

Depois instale as bibliotecas:

```bash
pip install sympy numpy scipy matplotlib
```

> **Dica:** no Linux ou no macOS, troque `python` por `python3` e `pip` por `pip3` se o comando não for encontrado.

Abra o terminal **na pasta onde está o arquivo** (ou use `cd caminho/da/pasta`).

---

## 2. Três jeitos de usar

### Jeito 1: modo interativo (o mais fácil)

```bash
python embalagem_custo_minimo.py
```

O programa mostra um menu e faz as perguntas. Para aceitar o valor entre colchetes, aperte **Enter**. Vírgula decimal funciona (`2,5`).

```
  [1] Lata   [2] Caixa   [3] Testes   [0] Sair
  Opção: 1
  Volume (ml): 350
  Preço por cm² da LATERAL (a) [1]:
  Preço por cm² das TAMPAS (b) [1]: 2
  Diâmetro de uma lata real (cm) [Enter para pular]:
```

Ao final, os gráficos abrem em janelas e também são salvos na pasta `figuras/`.

### Jeito 2: um comando direto (bom para gerar as figuras do relatório)

```bash
python embalagem_custo_minimo.py lata  --volume 350
python embalagem_custo_minimo.py lata  --volume 350 --preco-tampas 2 --real 6.6 12.2
python embalagem_custo_minimo.py caixa --volume 1000 --preco-fundo 2 --altura-max 12 --real 12 8 10.5
```

Para gráficos, acrescente ao final do comando:
- `--figuras NOME_DA_PASTA` salva os gráficos em PNG;
- `--mostrar` abre os gráficos em janelas.

### Jeito 3: rodar os testes

```bash
python embalagem_custo_minimo.py testes
```

Confere as afirmações do relatório, como a Figura 1 da proposta e a concordância entre os três métodos.

---

## 3. O que cada opção significa

| Opção | Para | Significado | Padrão |
|---|---|---|---|
| `--volume` | lata e caixa | volume em ml (= cm³) | obrigatório |
| `--preco-lateral` | lata | **a**: preço por cm² da lateral | 1 |
| `--preco-tampas` | lata | **b**: preço por cm² da tampa e do fundo | 1 |
| `--preco-fundo` | caixa | **p**: preço por cm² do fundo e da tampa | 1 |
| `--preco-laterais` | caixa | **q**: preço por cm² das quatro laterais | 1 |
| `--altura-max` | caixa | altura máxima da prateleira, em cm (opcional) | sem limite |
| `--real D H` | lata | diâmetro e altura de uma lata medida, em cm | — |
| `--real X Y Z` | caixa | comprimento, largura e altura de uma caixa medida, em cm | — |
| `--figuras PASTA` | lata e caixa | salva os gráficos em PNG | não salva |
| `--mostrar` | lata e caixa | abre os gráficos em janelas | não abre |

Com todos os preços iguais a 1, o "custo" é simplesmente a **área de material em cm²**.

Para ver a ajuda dentro do próprio programa: `python embalagem_custo_minimo.py --help` ou `python embalagem_custo_minimo.py lata --help`.

---

## 4. Como ler a saída

Cada execução imprime as etapas da metodologia, na ordem:

1. **Modelo:** a função custo e a restrição com os seus números.
2. **Solução exata:** a fórmula de Lagrange resolvida com letras pelo SymPy, a verificação do Teorema de Schwarz e duas provas de que é **mínimo** (2ª derivada e Hessiana orlada).
3. **Validação numérica:** uma tabela com a mesma resposta calculada de 3 ou 4 jeitos. **As linhas precisam bater.**
4. **Gráficos:** onde as figuras foram salvas.
5. **Real × ideal:** aparece só se você usar `--real`. Mostra quanto a embalagem medida gasta a mais.

---

## 5. Exemplos com as saídas reais

> As medidas `6.6 × 12.2` (lata) e `12 × 8 × 10.5` (caixa) são **exemplos inventados**, usados só para testar o programa. Troque pelas medidas que o grupo fizer no mercado.

### Exemplo A: lata de 350 ml com preços iguais

```bash
python embalagem_custo_minimo.py lata --volume 350 --figuras figuras/lata_350ml
```

```
============================================================================
1. MODELO — lata de 350 cm³
============================================================================
  Custo C(r, h) = 1·2πrh + 1·2πr²     Restrição: πr²h = 350

============================================================================
2. SOLUÇÃO EXATA (Lagrange com SymPy)
============================================================================
  Fórmula geral:  r = ∛( V·a/(2·π·b) )   e   h = (2·b/a) · r
  Schwarz (C_rh = C_hr): ok
  2ª derivada em 1 variável: C''(r*) = 4aV/r³ + 4πb = 37.6991 > 0 → mínimo
  Hessiana orlada: det = -7.916e+04 < 0 → MÍNIMO
  λ = 0.52368  (custo extra por cm³ a mais de volume)

============================================================================
3. VALIDAÇÃO NUMÉRICA (as três respostas precisam bater)
============================================================================
  Método                                      r          h       Custo
  Fórmula de Lagrange                   3.81911    7.63823    274.9328
  SymPy                                 3.81911    7.63823    274.9328
  Descida do gradiente (13 it.)         3.81911    7.63823    274.9328
  SciPy (SLSQP)                         3.81911    7.63823    274.9328

  Proporção ótima: altura/diâmetro = 1.000  (igual a b/a = 1.000)

============================================================================
4. GRÁFICOS
============================================================================
  Figuras salvas em: figuras/lata_350ml
```

O resultado bate com a Figura 1 da proposta: r ≈ 3,82 cm, h ≈ 7,64 cm e cerca de 275 cm² de material. A altura é igual ao diâmetro.

![Curvas de nível da lata de 350 ml](figuras/lata_350ml/lata_curvas_nivel.png)

Como ler o gráfico:
- as linhas cinza ligam latas de **mesmo custo**;
- a curva laranja reúne as latas de **350 ml**;
- no ótimo (ponto azul), a curva laranja só **encosta** numa curva cinza, e por isso ∇C e ∇g ficam paralelos;
- os pontos verdes são os passos da descida do gradiente chegando lá.

### Exemplo B: tampa 2× mais cara e comparação com uma lata medida

```bash
python embalagem_custo_minimo.py lata --volume 350 --preco-tampas 2 --real 6.6 12.2 --figuras figuras/lata_exemplo_real
```

Trecho final da saída:

```
============================================================================
3. VALIDAÇÃO NUMÉRICA (as três respostas precisam bater)
============================================================================
  Método                                      r          h       Custo
  Fórmula de Lagrange                   3.03123   12.12493    346.3936
  SymPy                                 3.03123   12.12493    346.3936
  Descida do gradiente (12 it.)         3.03123   12.12493    346.3936
  SciPy (SLSQP)                         3.03123   12.12493    346.3936

  Proporção ótima: altura/diâmetro = 2.000  (igual a b/a = 2.000)

============================================================================
4. GRÁFICOS
============================================================================
  Figuras salvas em: figuras/lata_exemplo_real

============================================================================
5. LATA REAL × IDEAL
============================================================================
  Volume medido: 417.4 cm³
  Real:  r = 3.30, h = 12.20 cm → custo 389.81
  Ótima: r = 3.21, h = 12.86 cm → custo 389.54
  A real gasta 0.1% a mais que a ótima.
  Ela seria ótima se a tampa custasse 1.85× o preço da lateral.
```

![Sensibilidade ao preço da tampa](figuras/lata_exemplo_real/lata_sensibilidade.png)

A proporção ideal **altura ÷ diâmetro é igual a b/a**, para qualquer volume. Por isso, a lata medida "denuncia" qual preço de tampa a tornaria ótima.

![Lata real sobre o mapa de curvas de nível](figuras/lata_exemplo_real/lata_curvas_nivel.png)

### Exemplo C: caixa de 1 litro com fundo reforçado e prateleira de 12 cm

```bash
python embalagem_custo_minimo.py caixa --volume 1000 --preco-fundo 2 --altura-max 12 --real 12 8 10.5 --figuras figuras/caixa_1litro
```

```
============================================================================
1. MODELO — caixa de 1000 cm³
============================================================================
  Custo C(x, y, z) = 2·2xy + 1·(2xz + 2yz)     Restrição: xyz = 1000  e  z ≤ 12

============================================================================
2. SOLUÇÃO EXATA (Lagrange com SymPy)
============================================================================
  Fórmula geral:  x = ∛( V·q/p )   e   z = (p/q) · x   (y = x)
  Schwarz (derivadas mistas iguais): ok
  Hessiana orlada 4×4: menores = [-126992.1, -190488.1] → MÍNIMO (todos negativos)

============================================================================
3. VALIDAÇÃO NUMÉRICA (as três respostas precisam bater)
============================================================================
  Método                                      x          y          z       Custo
  Fórmula (Lagrange/KKT)                9.12871    9.12871   12.00000    771.5114
  Descida do gradiente (14 it.)         9.12871    9.12871   12.00000    771.5114
  SciPy (SLSQP)                         9.12871    9.12871   12.00000    771.5114

  O ótimo livre teria z = 15.87 cm > 12 cm → limite ATIVO.
  Custo sobe de 755.95 para 771.51. μ = 9.5204: economia por cm a mais de prateleira.

============================================================================
4. GRÁFICOS
============================================================================
  Figura salva em: figuras/caixa_1litro/caixa_3d.png

============================================================================
5. CAIXA REAL × IDEAL
============================================================================
  Volume medido: 1008.0 cm³
  Real:  12.00 × 8.00 × 10.50 cm → custo 804.00
  Ótima: 9.17 × 9.17 × 12.00 cm → custo 775.93
  A real gasta 3.6% a mais que a ótima.
```

Sem a prateleira, a caixa ideal teria 15,87 cm de altura. Como esse valor passa do limite, o ótimo "bate no teto" de 12 cm. O **μ** diz quanto se economizaria com cada centímetro a mais de prateleira.

![Caixa ótima e caixa real em 3D](figuras/caixa_1litro/caixa_3d.png)

### Exemplo D: testes

```bash
python embalagem_custo_minimo.py testes
```

```
============================================================================
TESTES DE EXEMPLO
============================================================================
  [OK] Figura 1 da proposta: lata de 350 ml com preços iguais
         r = 3.82 cm, h = 7.64 cm, material = 274.9 cm²
  [OK] Altura/diâmetro ótimo = b/a  (b/a = 0,5 · 1 · 2 · 3)
         h/d = 0.500 · 1.000 · 2.000 · 3.000
  [OK] Caixa de 1 litro com preços iguais é um cubo
         10.000 × 10.000 × 10.000 cm
  [OK] SymPy reproduz a fórmula, confirma Schwarz e classifica como mínimo
  [OK] Lata: fórmula = gradiente = SciPy em 27 combinações de volume e preço
         maior erro relativo: 2.3e-06
  [OK] Caixa: fórmula = gradiente = SciPy em 54 combinações (com e sem prateleira)
         maior erro relativo: 4.8e-06
  [OK] λ é a derivada do custo mínimo em relação ao volume (λ = dC*/dV)
         λ = 0.659797   dC*/dV = 0.659797
  [OK] Prateleira de 6 cm: μ > 0 e μ = −dC*/dz_max
         μ = 29.7357   −dC*/dz_max = 29.7357

  Resultado: todos os testes passaram.
```

---

## 6. Usando com as embalagens do mercado

Para cada embalagem medida, rode uma linha:

```bash
python embalagem_custo_minimo.py lata  --volume 350 --real DIAMETRO ALTURA
python embalagem_custo_minimo.py caixa --volume 1000 --real COMPRIMENTO LARGURA ALTURA
```

- Meça em **centímetros**, de preferência com paquímetro.
- O programa compara a embalagem real com a ótima **de mesmo volume**, calculado pelas medidas. Por isso o `--volume` não interfere na seção 5.
- Copie a linha "A real gasta X% a mais que a ótima" para a tabela real × ideal do relatório.

---

## 7. Gerar o executável (entregável da proposta)

Use um ambiente virtual limpo. Sem isso, o executável pode quebrar ao abrir.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux/macOS
pip install sympy numpy scipy matplotlib pyinstaller
pyinstaller --onefile --name EmbalagemCustoMinimo embalagem_custo_minimo.py
```

O executável aparece na pasta `dist/`. Com dois cliques, ele abre direto no modo interativo. Para gerar o `.exe`, esses comandos precisam ser rodados **no Windows**.

---

## 8. Problemas comuns

| Mensagem | Solução |
|---|---|
| `ModuleNotFoundError: No module named 'sympy'` | Rode `pip install sympy numpy scipy matplotlib` |
| `python: command not found` | Use `python3`, ou instale o Python marcando *Add to PATH* |
| `error: the following arguments are required: --volume` | Todo comando de lata ou caixa precisa de `--volume` |
| Os gráficos não aparecem | Acrescente `--mostrar`, ou use `--figuras pasta` e abra os PNG |
| A primeira execução demora alguns segundos | É normal: o SymPy resolve o sistema com letras uma vez |
