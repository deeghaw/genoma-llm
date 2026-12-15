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
python3 run_experiment.py --quick   # versão curta (~1 min)
python3 run_experiment.py           # versão completa (alguns minutos)
python3 -m unittest discover -s tests -v
```

Sem `pip install`, sem GPU, sem internet. Python 3.10+.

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
4. **PyTorch + corpus maior** — sair do Python puro para medir a curva de
   escala em orçamentos de MB/GB, onde a hipótese realmente vive ou morre.
5. **Fitness por byte e por segundo** — selecionar genomas que aprendem
   melhor *por unidade de recurso*, não só melhor em absoluto.

## Licença

MIT.
