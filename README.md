# genoma-llm 🧬

> E se, em vez de uma arquitetura de rede neural definida à mão, a gente
> criasse um **algoritmo-DNA**: um genoma pequeno que se multiplica e se
> desdobra numa rede do tamanho da memória disponível na máquina?

Este repositório é o teste mínimo dessa ideia. Não é uma LLM de verdade —
é um experimento de viabilidade, pequeno o bastante para rodar em Python
puro, sem nenhuma dependência, e honesto o bastante para mostrar onde a
ideia quebra.

## A ideia

Uma LLM comum é um prédio já construído: alguém definiu camadas, larguras
e ligações, e o treino só ajusta os pesos dentro dessa forma.

O DNA não funciona assim. Ele não guarda o mapa de cada neurônio — guarda
um **programa de desenvolvimento**: divide, diferencia, conecta, poda.
Genoma pequeno, organismo gigante.

Aqui, o equivalente é:

| Biologia | genoma-llm |
|---|---|
| Genoma (genótipo) | 12 genes em float32 = **48 bytes** |
| Desenvolvimento | `develop(genoma, orçamento)` desdobra o genoma numa arquitetura |
| Organismo (fenótipo) | Rede neural de caracteres que ocupa o orçamento de memória |
| Diferenciação celular | Cada neurônio "nasce" tanh, relu ou sigmoid, conforme os genes |
| Conexões locais | Gene de localidade: vizinhos próximos conectam mais |
| Apoptose / poda | Weight decay genético + máscara esparsa regenerável |
| Mutação e seleção | Algoritmo genético sobre o genoma, fitness = loss de validação |
| Ambiente | Corpus de texto; o genoma define *como* aprender, os dados ensinam *o quê* |

O mesmo genoma, com mais memória, vira uma rede maior — igual ao mesmo
DNA gerando um organismo maior quando há recurso. A pergunta do
experimento é se essa rede maior é também **melhor**.

## Como rodar

```bash
python3 run_experiment.py --quick    # v1 curta (~1 min), Python puro
python3 run_experiment.py            # v1 completa (alguns minutos)
python3 run_experiment_v2.py --quick # v2 curta (requer numpy)
python3 run_experiment_v2.py         # v2 completa (~8 min)
python3 -m unittest discover -s tests -v
```

A v1 não precisa de `pip install`, GPU nem internet. A v2 usa numpy.
Python 3.10+.

## Rodar na sua máquina (preset local, 50% do desempenho)

Windows, no PowerShell, dentro da pasta clonada:

```powershell
git pull
py -m pip install numpy
py run_local.py --preset leve --device cpu   # teste de fumaça, CPU
```

Para usar a GPU NVIDIA (RTX série 50 exige PyTorch com CUDA 12.8):

```powershell
py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
py -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
py run_local.py --preset metade
```

O preset `metade` usa **metade das threads da CPU** e **metade da VRAM**,
corpus de 1,2 milhão de caracteres, evolução com fitness em três
orçamentos (64 + 256 + 1024 KiB — a correção da v2.1, depois que a
replicação da v2 com outra semente não repetiu o resultado e a primeira
rodada em GPU colapsou a partir de 1 MiB), lr escalado por orçamento,
cosine decay e grad clipping e escala de 16 KiB até
**4 MiB em CPU** ou **16 MiB em GPU**. Sem PyTorch/CUDA, cai para
CPU/numpy automaticamente. A semente padrão é a 1, justamente a que
quebrou na v2. Resultados em `RESULTS_LOCAL.md` (fora do git). A rodada do preset
`metade` numa RTX 5060 (semente 1) deu **5/5**: escala monotônica de
16 KiB a 16 MiB e vitória sobre a baseline em todos os orçamentos —
detalhes em [RESULTS_LOCAL_RTX5060.md](RESULTS_LOCAL_RTX5060.md).

## v2 — corpus maior, contexto longo, treino longo

A v1 saturou: com ~3 mil caracteres de corpus e contexto de até 6
caracteres, qualquer rede parava no mesmo loss, tivesse ela 4 ou 64 KiB.
A v2 corrige os gargalos sem mudar a ideia:

- **Corpus ~130x maior**: português sintético gerado por gramática
  (`src/genoma_llm/corpus_v2.py`), ~400 mil caracteres de treino e 40 mil
  de validação de outra semente — combinações nunca vistas, mesma
  gramática. Parágrafos têm protagonista, cidade, tema e fatos que
  voltam depois, para memória extra ter o que aprender.
- **Contexto longo no genoma**: o gene de contexto agora decodifica para
  16–64 caracteres (na v1 eram 3–6, o que limitava qualquer rede).
- **Treino de verdade**: numpy com Adam e batches, 2.500 passos por rede,
  orçamentos de 16 KiB a 512 KiB, baseline fixa mais forte (contexto 24,
  duas camadas densas).
- Mesmos 12 genes, mesmo genoma de 48 bytes, mesma pergunta: **o mesmo
  genoma, com mais memória, vira uma rede melhor?**

Resultados em [RESULTS_V2.md](RESULTS_V2.md). Limitação nova e óbvia: o
corpus é sintético — ele prova (ou refuta) a escala dentro daquela
gramática, não em português real. O passo seguinte seria corpus real
grande, que exige download e licença limpa.

## O que o experimento mede

Três perguntas, três medições (resultados em [RESULTS.md](RESULTS.md)):

1. **Aprende?** Um genoma de 48 bytes gera uma rede que prevê texto
   melhor que o acaso (`ln(vocab)`)?
2. **Escala?** O *mesmo* genoma evoluído, desenvolvido com 4 KiB, 16 KiB
   e 64 KiB de orçamento, melhora conforme a memória cresce?
3. **Bate o desenho à mão?** Com o mesmo orçamento, o genoma evoluído
   vence uma arquitetura fixa clássica (contexto 4, embedding 8, uma
   camada densa de tanh) e um genoma aleatório não evoluído?

A tarefa é prever o próximo caractere num corpus pequeno em português
(`data/corpus.txt`, ~3 mil caracteres). O orçamento conta parâmetros em
float32 — embeddings, pesos não-nulos, vieses e saída. A máscara de
conexões não entra na conta porque ela é **regenerável** a partir do
genoma e das posições das células, igual ao corpo não guardar a planta
de cada célula.

## Estrutura

```
src/genoma_llm/
  genome.py      # os 12 genes, mutação, recombinação
  develop.py     # genoma + orçamento -> arquitetura (o "desdobramento")
  model.py       # a rede desenvolvida (embedding + MLP esparso, backprop)
  data.py        # corpus e amostras de próximo caractere
  experiment.py  # evolução do genoma + teste de escala + veredito
data/corpus.txt  # texto de treino/validação
tests/           # orçamento respeitado, crescimento, determinismo, aprendizado
run_experiment.py
RESULTS.md       # saída da última execução completa
```

## Limitações (leia antes de empolgar)

- **Não é um transformer.** É um MLP de caracteres com contexto curto.
  A ideia testada é o *desenvolvimento* da arquitetura, não o mecanismo
  de atenção.
- **O orçamento é teórico.** Conta parâmetros float32; o Python por baixo
  gasta muito mais memória que isso. Num sistema sério, os pesos
  esparsos viveriam num formato compacto de verdade.
- **Os genes foram desenhados à mão.** O espaço de genomas possíveis é
  uma escolha humana — a evolução só navega dentro dele. Um genoma
  "de verdade" codificaria regras mais primitivas (tipo autômato
  celular) e deixaria a estrutura emergir mais livremente.
- **Corpus minúsculo, treino curto.** Diferenças de loss na casa dos
  centésimos podem ser ruído. O sinal que importa é a *tendência* com
  o orçamento, não o terceiro decimal.
- **Encher memória não é inteligência.** Sem seleção, poda e dados,
  multiplicar neurônio é só uma fork bomb com autoestima. O experimento
  inclui os três freios de propósito.

## Próximos passos possíveis

1. **Genoma que gera pesos, não só forma** — uma redezinha (CPPN, estilo
   HyperNEAT) que recebe a posição de dois neurônios e devolve o peso da
   conexão. Aí o fenótipo inteiro nasce do genoma, não só o esqueleto.
2. **Blocos de transformer gerados por gene** — profundidade, cabeças de
   atenção e largura como genes; desenvolvimento monta o transformer do
   tamanho do orçamento.
3. **Apoptose de verdade durante o treino** — neurônios pouco usados
   morrem e liberam orçamento para os vizinhos crescerem.
4. **Corpus real + orçamentos de MB/GB** — a v2 fez corpus maior e treino
   longo em numpy; falta texto real (licença limpa) e escala onde a
   hipótese realmente vive ou morre.
5. **Fitness por byte e por segundo** — selecionar genomas que aprendem
   melhor *por unidade de recurso*, não só melhor em absoluto.

## v3 — o genoma gera os pesos (CPPN)

Nas v1/v2 o genoma definia a forma e os pesos nasciam aleatórios. Na v3
o genoma é uma CPPN de 253 pesos (**1.012 bytes**) que recebe as
coordenadas de cada conexão e devolve o peso dela — o fenótipo inteiro
(embeddings, pesos, vieses, saída) nasce do genoma, em qualquer
orçamento, com ruído de desenvolvimento determinístico para quebrar a
simetria dos pesos vizinhos.

```powershell
py run_v3.py --preset leve     # CPU, ~1 min
py run_v3.py --preset metade   # GPU, evolução maior, até 16 MiB
```

Compara três origens de peso na mesma arquitetura: init aleatório +
treino, CPPN puro sem treino e CPPN-init + treino. Resultado do preset
leve em [RESULTS_V3.md](RESULTS_V3.md) e do preset `metade` numa RTX
5060 em [RESULTS_V3_RTX5060.md](RESULTS_V3_RTX5060.md): CPPN puro perde
feio para o acaso e piora ao crescer; CPPN-init vence o init aleatório
de 64 KiB a 4 MiB por margens pequenas, mas perde em 16 MiB. Nesta
escala, o genoma bom define a forma e o gradiente escreve os pesos.

## Licença

MIT.


## V4 (em construção) — Maria forrageia a Wikipedia

A criatura ganhou nome: **Maria**, batizada pela namorada do Rodrigo.

A criatura ganha ambiente: acesso **somente leitura e direcionado** à
Wikipedia em português, via API pública. O repositório guarda o genoma
e o forrageador; o conhecimento fica na Wikipedia e o cache de leitura
em `data/wiki/` na máquina de quem roda (fora do git), com
`manifest.jsonl` registrando fonte, data e licença (CC BY-SA) de cada
artigo lido. Nada de salvar o conhecimento da humanidade no repo.

```powershell
py run_forage.py --busca fotossintese --limite 5
py run_forage.py --categoria Biologia --limite 20
```

Fase 2 pronta: tokenizer BPE byte-level treinado no próprio acervo e
transformer definido pelo genoma (profundidade, cabeças, contexto e
FFN nos genes; d_model resolvido para caber no orçamento).

```powershell
py run_v4.py --preset leve    # smoke test no acervo atual
py run_v4.py --preset metade  # 64 MiB de orçamento, metade da VRAM
```

Para encher a biblioteca sem engasgar na API, há o importador do dump
oficial offline da Wikipedia PT (baixa uma vez, importa em streaming
para o mesmo acervo/manifest, sem reler o que já foi lido):

```powershell
py run_dump.py   # ~2,6 GiB uma vez; importa 50 milhões de caracteres
```

A criatura tem memória: cada rodada salva checkpoint em
`data/checkpoint-<preset>.pt` (fora do git) e a próxima continua de
onde parou, em vez de recomeçar do zero; `--novo` apaga esse passado.
O checkpoint guarda o melhor ponto de validação (não o estado
sobreajustado) e a parada antecipada corta o treino quando a validação
para de melhorar. Se o acervo crescer 50% desde o treino do tokenizer,
ele retreina sozinho e a memória é transplantada para o vocabulário
novo pelos tokens com os mesmos bytes — ela troca de vocabulário sem
esquecer a infância. (Trocar de corpo, via genoma evoluído novo, ainda
recomeça os pesos: é troca de geração.)

No fim de cada rodada ela faz uma prova de raciocínio de 200 questões
geradas por regra, com semente nova a cada rodada (aritmética,
sequência, comparação, silogismo e problemas de duas etapas; nunca
entra no treino): nota é a fração em que ela prefere a continuação
certa à errada — 50% é chute entre duas, e o p-valor contra o chute é
impresso junto.

O corpo evolui: `py run_evolve.py` roda seleção sobre o genoma do
transformer (população, crossover, mutação, elitismo), com fitness =
loss de validação − 1,5 × nota da prova por padrão, e salva o vencedor em
`data/genome-evoluido.json` para o `run_v4.py` usar. A comparação é
pareada (mesma prova para toda a geração) e com tokens por passo
constantes entre contextos, para a seleção não premiar simplesmente
quem leu mais. Leitura e raciocínio são medidos separados de propósito:
crescer não é o mesmo que ficar mais inteligente, e o fitness precisa
enxergar os dois.

## Painel de treino, experiência e chat

O estado operacional e o próximo fluxo estão em
[GROWTH.md](GROWTH.md). Para executar o ciclo pela interface local:

```powershell
py run_ui.py
```

Abra `http://127.0.0.1:8765`. O painel aciona evolução, geração de currículo,
treino V4, experiência STaR e ajuste de diálogo; também inicia checkpoints para
chat local. É possível acompanhar a saída dos scripts, o total estimado de
neurônios ocultos e o gráfico de ativações por camada durante as respostas.
A métrica do gráfico é um proxy de atividade, não uma medição direta de pesos
sinápticos.

A interface permite escolher a origem de cada etapa. Treino continua o genoma
do checkpoint selecionado (`--manter-corpo`), experiência e diálogo salvam
checkpoints próprios, e tarefas de script são executadas uma por vez. A
interface escuta apenas em `127.0.0.1`; os modelos e dados não são enviados a
serviços externos.
