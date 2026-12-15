# Resultado v3 — CPPN no preset metade (RTX 5060, semente 1)

Rodado por Rodrigo na própria máquina. Corpus de 1.200.522 caracteres,
arquitetura fixa na receita vencedora do preset local, evolução da CPPN
com fitness de treino curto em 256 KiB (população 12, 6 gerações;
melhor fitness 1,297 → 1,259).

| Orçamento | CPPN puro (sem treino) | Init aleatório + treino | CPPN-init + treino |
|---|---|---|---|
| 64 KiB | 4,442 | 1,039 | **1,023** |
| 256 KiB | 5,865 | 0,653 | **0,622** |
| 1 MiB | 7,905 | 0,525 | **0,508** |
| 4 MiB | 9,825 | 0,476 | **0,471** |
| 16 MiB | 11,380 | **0,397** | 0,434 |

Leitura:

- **CPPN puro não é viável nesta escala**: sem treino por gradiente, o
  loss piora com o tamanho (4,44 → 11,38) — os pesos gerados não
  carregam a tarefa, e a estrutura gerada amplifica o erro ao crescer.
- **CPPN-init ajuda um pouco, até certo tamanho**: venceu o init
  aleatório de 64 KiB a 4 MiB por margens pequenas (0,005–0,031), mas
  perdeu em 16 MiB (0,434 contra 0,397). A vantagem da estrutura
  gerada existe, mas não escala até o maior orçamento com esta
  quantidade de evolução.
- A evolução da CPPN estagnou depois da geração 1 (melhor fitness
  parado em ~1,26), sinal de que o gargalo é busca/pressão seletiva,
  não só tamanho de população.

Conclusão da v3: nesta escala, o genoma bom define a **forma** da rede
(v1/v2, 48 bytes) e o gradiente escreve os pesos; gerar os pesos por
CPPN rende uma vantagem pequena e temporária como inicialização, não
uma substituição do treino.

Amostra do CPPN-init em 16 MiB:

> maria vive em curitiba e trabalha como professora. se juntar dinheiro
> suficiente, oacia compra um caderno respondeu que estava guardado na
> caixa. a historia de carolina e trabalha como progessora. perto da
> casa de juatar do meiro e aza vassou para a ontes, andos de bici
