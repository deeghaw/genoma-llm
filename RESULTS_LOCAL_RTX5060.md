# Resultado local — preset metade na RTX 5060 (semente 1)

Rodado por Rodrigo na própria máquina (RTX 5060 via PyTorch/CUDA, 4 de 8
threads, metade da VRAM), corpus de 1.200.522 caracteres de treino e
80.142 de validação, 2.000 passos por rede. É a semente que quebrou na
v2 e colapsou na primeira rodada local; com fitness em 64+256+1024 KiB,
lr escalado por orçamento, cosine decay e grad clipping, o veredito foi
**5/5 SIM**.

Evolução: melhor fitness 1,778 → 1,566 (geração 1) e média
2,230 → 1,725. O genoma vencedor trocou o perfil profundo/esparso/tanh
por **uma camada larga relu** (contexto 16, embedding 24).

| Orçamento | Baseline fixa | Genoma evoluído | Perplexidade do genoma |
|---|---|---|---|
| 16 KiB | 1,968 | **1,646** | 5,19 |
| 64 KiB | 1,472 | **1,038** | 2,82 |
| 256 KiB | 1,161 | **0,658** | 1,93 |
| 1 MiB | 1,437 | **0,526** | 1,69 |
| 4 MiB | 1,563 | **0,475** | 1,61 |
| 16 MiB | 1,572 | **0,459** | 1,58 |

Escala monotônica de 16 KiB a 16 MiB (1.000x de memória, loss de 1,646
para 0,459) e vitória sobre a baseline em todos os orçamentos. As
curvas ainda desciam no passo 2.000, então treino mais longo deve
melhorar os números.

Ressalvas: corpus sintético e uma semente. Na primeira rodada a rede
de 16 MiB usou só 7,2 MiB do orçamento por um limite do solver de
largura; corrigido o solver, Rodrigo rodou de novo e a rede nasceu com
18.629 neurônios e 4.194.111 parâmetros (16.383,2 de 16.384 KiB),
loss **0,396** e perplexidade **1,49** — o restante da tabela repetiu
exatamente, como esperado numa execução determinística. A amostra da
rodada com orçamento cheio já sai quase gramatical:

> maria vive em curitiba e trabalha como professora. se juntar dinheiro
> suficiente, pedre compra um boralho trabalha como cozinheira.
> perguntaram a idade de ferram na feira, e a resposta foi nove e meio
> anos e ainda lembra do primeiro dianco o meca em quitandinha, todo mu

Amostra gerada pela maior rede:

> maria vive em curitiba e trabalha como professora. sebo que o comeca
> em custana caro, entao carros na feira de anota tudianu antes da
> cantar do cadaril, perto do feira lente e anota tudo num caderno
> cresce um pe de jorave de fenia e senvar perto do fazenda. quando o ben

Genoma vencedor (48 bytes):

```json
{
  "depth": 0.134364, "context": 0.002106, "embedding_share": 0.445387,
  "width_ratio": 0.799116, "density": 0.515561, "locality": 0.449491,
  "act_tanh": 0.563604, "act_relu": 0.943587, "act_sigmoid": 0.176749,
  "init_scale": 0.541412, "learning_rate": 0.939149, "weight_decay": 0.381204
}
```
