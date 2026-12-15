# Resultados do teste de viabilidade

- Genoma evoluido: **48 bytes** (12 genes em float32)
- Loss do acaso: **3.332** (vocabulario de 28 simbolos)

## Evolucao do genoma

| Geracao | Melhor loss | Loss media |
|---|---|---|
| 0 | 2.236 | 2.449 |
| 1 | 2.222 | 2.326 |
| 2 | 2.192 | 2.268 |

## Escala: mesmo genoma, mais memoria

| Orcamento | Modelo | Parametros | Loss val | Perplexidade | Arquitetura |
|---|---|---|---|---|---|
| 4 KiB | baseline fixa (a mao) | 984 | 2.258 | 9.57 | contexto=4 emb=8 ocultas=[12] params=984 (3.8 KiB de 4 KiB) |
| 4 KiB | genoma aleatorio | 976 | 2.306 | 10.03 | contexto=3 emb=12 ocultas=[14 -> 10] params=976 (3.8 KiB de 4 KiB) |
| 4 KiB | genoma evoluido | 975 | 2.234 | 9.34 | contexto=3 emb=5 ocultas=[14 -> 17] params=975 (3.8 KiB de 4 KiB) |
| 16 KiB | baseline fixa (a mao) | 4095 | 2.281 | 9.79 | contexto=4 emb=8 ocultas=[63] params=4095 (16.0 KiB de 16 KiB) |
| 16 KiB | genoma aleatorio | 4016 | 2.261 | 9.59 | contexto=3 emb=16 ocultas=[57 -> 42] params=4016 (15.7 KiB de 16 KiB) |
| 16 KiB | genoma evoluido | 4032 | 2.233 | 9.33 | contexto=3 emb=16 ocultas=[36 -> 44] params=4032 (15.8 KiB de 16 KiB) |
| 64 KiB | baseline fixa (a mao) | 16356 | 2.368 | 10.68 | contexto=4 emb=8 ocultas=[264] params=16356 (63.9 KiB de 64 KiB) |
| 64 KiB | genoma aleatorio | 16246 | 2.255 | 9.54 | contexto=3 emb=16 ocultas=[163 -> 120] params=16246 (63.5 KiB de 64 KiB) |
| 64 KiB | genoma evoluido | 16087 | 2.239 | 9.39 | contexto=3 emb=16 ocultas=[102 -> 124] params=16087 (62.8 KiB de 64 KiB) |

## Veredito

- **SIM** — aprende melhor que acaso
- **NAO** — escala com memoria
- **SIM** — bate baseline no maior orcamento

## Amostra gerada (maior rede do genoma evoluido)

> o dnaro de o des del que diveo destrue o nao  ora que tru. jranisigutram gonao daraprove o orumragrutram is o crev do dol a genos ar contde dem d

## Genoma vencedor

```json
{
  "depth": 0.373484,
  "context": 0.129606,
  "embedding_share": 0.255605,
  "width_ratio": 0.898678,
  "density": 0.940736,
  "locality": 1.0,
  "act_tanh": 0.47701,
  "act_relu": 0.971069,
  "act_sigmoid": 0.260492,
  "init_scale": 1.0,
  "learning_rate": 0.813601,
  "weight_decay": 0.014042
}
```
