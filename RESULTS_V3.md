# Resultados v3 — genoma CPPN gera os pesos (preset leve)

- Backend: CPU (numpy); semente 1
- Corpus: 200191 caracteres; loss do acaso: 3.296
- Genoma CPPN: **1012 bytes** gerando todos os pesos da rede

## Evolucao da CPPN

| Geracao | Melhor fitness | Fitness media |
|---|---|---|
| 0 | 2.291 | 2.473 |
| 1 | 2.284 | 2.385 |
| 2 | 2.278 | 2.377 |

## Origem dos pesos por orcamento

| Orcamento | Modelo | Parametros | Loss val | Perplexidade |
|---|---|---|---|---|
| 16 KiB | cppn puro (sem treino) | 4080 | 3.687 | 39.92 |
| 16 KiB | init aleatorio + treino | 4080 | 1.977 | 7.22 |
| 16 KiB | cppn-init + treino | 4080 | 1.995 | 7.35 |
| 64 KiB | cppn puro (sem treino) | 16196 | 3.622 | 37.40 |
| 64 KiB | init aleatorio + treino | 16196 | 1.651 | 5.21 |
| 64 KiB | cppn-init + treino | 16196 | 1.659 | 5.25 |
| 256 KiB | cppn puro (sem treino) | 65533 | 3.793 | 44.40 |
| 256 KiB | init aleatorio + treino | 65533 | 1.366 | 3.92 |
| 256 KiB | cppn-init + treino | 65533 | 1.368 | 3.93 |

## Veredito

- **NAO** — cppn puro melhor que acaso
- **NAO** — cppn init bate aleatorio no maior orcamento
- **SIM** — cppn init escala com memoria
- **SIM** — evolucao melhorou a cppn

## Amostra gerada

> maria vive em curitiba e trabalha como professora. vatesse armardo e coistrria se o muaro essardo estrama poste ontegorta. em isveritader nesce de perterie e vela em desronhom e emania, osde mento femue o que vatiso do vintere es ligu dunterdeia de cimilo, loncritina e 
