# Resultados v2 — corpus maior, contexto longo, treino longo

- Corpus: **400218 caracteres** de treino, 40062 de validacao (sementes diferentes), vocabulario de 27 simbolos
- Genoma evoluido: **48 bytes**; loss do acaso: **3.296**
- Treino final: 2500 passos de batch 64 por rede (Adam)

## Evolucao do genoma (orcamento de 64 KiB)

| Geracao | Melhor loss | Loss media |
|---|---|---|
| 0 | 1.991 | 2.257 |
| 1 | 1.793 | 2.077 |
| 2 | 1.720 | 1.846 |

## Escala: mesmo genoma, mais memoria

| Orcamento | Modelo | Contexto | Parametros | Loss val | Perplexidade | Arquitetura |
|---|---|---|---|---|---|---|
| 16 KiB | baseline fixa (a mao) | 24 | 3827 | 1.949 | 7.02 | contexto=24 emb=16 ocultas=[8 -> 8] params=3827 (14.9 KiB de 16 KiB) |
| 16 KiB | genoma evoluido | 16 | 3964 | 1.862 | 6.44 | contexto=16 emb=24 ocultas=[10 -> 9] params=3964 (15.5 KiB de 16 KiB) |
| 64 KiB | baseline fixa (a mao) | 24 | 16139 | 1.395 | 4.04 | contexto=24 emb=16 ocultas=[35 -> 35] params=16139 (63.0 KiB de 64 KiB) |
| 64 KiB | genoma aleatorio | 16 | 16236 | 1.408 | 4.09 | contexto=16 emb=24 ocultas=[73 -> 54] params=16236 (63.4 KiB de 64 KiB) |
| 64 KiB | genoma evoluido | 16 | 16149 | 1.230 | 3.42 | contexto=16 emb=24 ocultas=[44 -> 38] params=16149 (63.1 KiB de 64 KiB) |
| 256 KiB | baseline fixa (a mao) | 24 | 65073 | 1.046 | 2.85 | contexto=24 emb=16 ocultas=[121 -> 121] params=65073 (254.2 KiB de 256 KiB) |
| 256 KiB | genoma evoluido | 16 | 65078 | 0.838 | 2.31 | contexto=16 emb=24 ocultas=[152 -> 130] params=65078 (254.2 KiB de 256 KiB) |
| 512 KiB | baseline fixa (a mao) | 24 | 130457 | 1.046 | 2.85 | contexto=24 emb=16 ocultas=[209 -> 209] params=130457 (509.6 KiB de 512 KiB) |
| 512 KiB | genoma evoluido | 16 | 130881 | 0.712 | 2.04 | contexto=16 emb=24 ocultas=[262 -> 225] params=130881 (511.3 KiB de 512 KiB) |

## Veredito

- **SIM** — aprende melhor que acaso
- **SIM** — escala com memoria
- **SIM** — escala monotona
- **SIM** — bate baseline no maior orcamento
- **SIM** — evolucao melhorou o genoma

## Amostra gerada (maior rede do genoma evoluido)

> maria vive em curitiba e trabalha como professora. a crisce um nio cose novatio, e rem do mercas e ofer amarcao comucrostrante trinta e meio e munhos da sales de balsta camsca em perto do sios antio careino de campre uma que mistereno mustavo custove a moco do par loa, 

## Genoma vencedor

```json
{
  "depth": 0.41496,
  "context": 0.0,
  "embedding_share": 0.798228,
  "width_ratio": 0.44797,
  "density": 0.909746,
  "locality": 0.566066,
  "act_tanh": 0.596901,
  "act_relu": 0.965983,
  "act_sigmoid": 0.043855,
  "init_scale": 0.825987,
  "learning_rate": 0.76017,
  "weight_decay": 0.547441
}
```
