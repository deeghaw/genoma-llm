# Plano de crescimento da Maria

Ordem importa: conhecimento → seleção → ensino → corpo. Corpo maior
sem comida proporcional só decora mais rápido (regra prática:
~20 tokens de treino por parâmetro).

Estado em 2026-12-15: acervo de 53M caracteres / 16,6M tokens, corpo
evoluído de 15,7M parâmetros, validação 3,289, prova de raciocínio
116/200 (58%, p=0,014).

## Etapa 1 — mais acervo (o dump já está na máquina)

```powershell
py run_dump.py --limite-caracteres 300000000
```

Meta: ~90M tokens. Sem download novo, sem API.

## Etapa 2 — evolução justa com mais pressão

```powershell
git pull
py run_evolve.py --populacao 8 --geracoes 5 --passos 200
```

Tokens por passo constantes entre corpos, prova pareada por geração
e peso da prova no fitness maior (`--peso-prova`, padrão 1.5), para a
seleção não ser dominada só pelo loss de leitura.

## Etapa 3 — currículo de raciocínio (aula, não prova)

```powershell
py run_curriculum.py
py run_v4.py --preset metade
```

Exercícios com passo a passo em formatos diferentes dos da prova,
misturados ao acervo no treino. A prova segue intocada, com semente
nova a cada rodada.

## Etapa 4 — corpo maior, só com comida proporcional

```powershell
py run_v4.py --preset crescimento
```

Orçamento de 128 MiB (~31M parâmetros) e 6.000 passos. Só vale depois
das etapas 1–3; antes disso é decoreba com mais espaço.

## Termômetro

A prova de 200 questões com p-valor, a cada rodada. Crescimento
(parâmetros, loss) e inteligência (prova) são medidos separados de
propósito: a hipótese do projeto é testar se um acompanha o outro.
