# genoma-llm 🧬

> E se, em vez de uma arquitetura de rede neural definida à mão, a gente
> criasse um **algoritmo-DNA**: um genoma pequeno que se multiplica e se
> desdobra numa rede do tamanho da memória disponível na máquina?

Este repositório é um experimento de viabilidade: um genoma minúsculo
define o desenvolvimento de uma rede neural, e o ambiente (texto,
currículo, experiência e conversa) ensina o que ela deve aprender.
Funciona em Python puro nas versões iniciais e usa NumPy/PyTorch na
evolução do projeto.

## A ideia

Uma LLM comum é um prédio já construído: alguém definiu camadas, larguras
e ligações, e o treino só ajusta os pesos dentro dessa forma.

O DNA não funciona assim. Ele não guarda o mapa de cada neurônio — guarda
um **programa de desenvolvimento**: divide, diferencia, conecta, poda.
Genoma pequeno, organismo grande.

| Biologia | genoma-llm |
|---|---|
| Genoma (genótipo) | 12 genes em float32 = **48 bytes** (ou CPPN na v3+) |
| Desenvolvimento | `develop(genoma, orçamento)` desdobra o genoma numa arquitetura |
| Organismo (fenótipo) | Rede neural que ocupa o orçamento de memória |
| Diferenciação celular | Cada neurônio nasce tanh, relu ou sigmoid, conforme os genes |
| Conexões locais | Gene de localidade: vizinhos próximos conectam mais |
| Apoptose / poda | Weight decay genético + máscara esparsa regenerável |
| Mutação e seleção | Algoritmo genético sobre o genoma; fitness = loss de validação (e prova na V4) |
| Ambiente | Acervo de textos, currículo e experiência; o genoma define *como* aprender, os dados ensinam *o quê* |

O mesmo genoma, com mais memória, vira uma rede maior — igual ao mesmo
DNA gerando um organismo maior quando há recurso.

## GENOMA V5 — genética reguladora e organismos modulares

A V5 introduz uma genética de 13 genes (estrutura + experts MoE +
regulação + plasticidade), organismos com parâmetros **totais vs.
ativos** honestamente contados, crescimento com herança de pesos,
treino com BF16/acumulação/retomada e evolução com niching e
linhagem. A infraestrutura de formação inclui ainda init indireto por
CPPN V5, treino por módulos (congelar corpo / treinar experts novos),
offload de experts para CPU, poda (apoptose) de experts em novo
checkpoint e geração com cache KV. Ver [V5.md](V5.md).

```bash
py run_evolve_v5.py --populacao 4 --geracoes 2 --passos 40 --budget-mib 8
py run_v5.py --genome data/genome-v5.json --budget-mib 64 --steps 500
py run_v5.py --resume --checkpoint data/checkpoint-v5-grown.pt --treinar-experts-novos
py run_prune.py --checkpoint data/checkpoint-v5-moe16-ciclo.pt --target-experts 8
```

## Estado atual (V4 — Maria)

A criatura ganhou nome: **Maria**. O foco agora é desenvolver, treinar e
acumular experiência **no mesmo corpo**, mantendo mudanças de genoma
explícitas. Os dados locais ficam em `data/`, ignorados pelo Git.

Estado local verificado em 2026-12-16:

- **Acervo** (`data/wiki/`): 99.654 textos, ~661,8 milhões de caracteres
  lidos pelo `corpus_text()` (99.616 artigos legados da Wikipedia em
  português + 23 livros de domínio público do Project Gutenberg + 15
  artigos curados da Wikipedia). Cada item novo tem fonte, data, licença
  e (quando houver) autor registrados em `data/wiki/manifest.jsonl`.
- **Tokenizer**: BPE byte-level de vocabulário 4.096 treinado em
  653.219.570 caracteres; o acervo cresceu ~1,3% desde então, abaixo do
  limiar de retreinamento automático (50%).
- **Corpo principal** (`data/checkpoint-metade.pt`): genoma próprio,
  4.096 tokens, **5.900 passos acumulados**, 16.568.827 parâmetros no
  `state_dict`; forma reconstruída com 3 camadas, `d_model=640`, 10
  cabeças, contexto 512, FFN 1.577 e ~6.651 neurônios ocultos estimados.
- **Genoma evoluído** (`data/genome-evoluido.json`): fitness 5,1398, mas
  seu genoma **não corresponde** ao genoma guardado no checkpoint. Não
  trate esse candidato como se já fosse o corpo treinado.
- **Aprendizado recursivo**: experiência e diálogo atualizam o checkpoint
  selecionado no próprio lugar, preservando genoma e identidade do corpo.
  Checkpoints `checkpoint-experiencia.pt` e `checkpoint-dialogo.pt` são
  artefatos legados; a UI destaca o arquivo atualizado mais recentemente.
- **Prova de raciocínio** (`src/genoma_llm/reasoning.py`): 200 questões
  geradas por regra, semente nova a cada rodada, sempre fora do treino.

## Rodar e testar

Requisitos: Python 3.10+; PyTorch com CUDA é opcional (a V4 usa GPU se
disponível e cai para CPU). NumPy é usado nas versões 2.x.

```powershell
py -m pip install numpy
py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
py -m unittest discover -s tests -v
```

As versões históricas continuam reproduzíveis:

```powershell
py run_experiment.py --quick        # v1 curta (~1 min), Python puro
py run_experiment.py                # v1 completa
py run_local.py --preset leve --device cpu
py run_local.py --preset metade     # requer numpy/PyTorch
py run_experiment_v2.py --quick     # v2 curta (requer numpy)
py run_experiment_v2.py             # v2 completa
py run_v3.py --preset leve          # v3: genoma CPPN gera pesos
py run_v3.py --preset metade        # v3 na GPU, evolução maior
```

## V4 — acervo, treino, experiência e diálogo

### 1. Acervo de fontes confiáveis

O forrageador lê somente fontes públicas e licenciadas, guarda o cache
local em `data/wiki/` e registra procedência em `manifest.jsonl`. Nada
disso é versionado no Git.

```powershell
py run_forage.py --busca fotossintese --limite 5
py run_forage.py --categoria Biologia --limite 20
py run_forage.py --titulos "Lógica; Estatística; DNA" --limite 3
py run_forage.py --curriculo --limite 5
py run_forage.py --curadoria --limite 40      # destaques + títulos fundamentais
py run_forage.py --gutenberg --limite 5       # Project Gutenberg em português
py run_forage.py --fonte wikibooks --titulos "Filosofia" --limite 1
py run_forage.py --arquivo livro.txt --titulo "Meu livro" --licenca "CC BY 4.0"
py run_dump.py                                # dump oficial da Wikipedia PT
```

- Projetos Wikimedia suportados: Wikipedia, Wikisource e Wikilivros em
  português (`--fonte`); a API usa pausa educada, retry com backoff e
  respeita HTTP 429.
- O catálogo curado fica em `src/genoma_llm/catalog.py` e inclui
  categorias, títulos fundamentais e 23 livros do Project Gutenberg.
- Livros do Gutenberg entram pelo importador local (`src/genoma_llm/sources.py`),
  que remove o cabeçalho/rodapé legal e registra autor, URL e licença de
  domínio público. Em ambientes com certificado SSL local problemático,
  o download usa `curl` como alternativa.
- `--arquivo` exige título e licença declarada; o texto entra como
  `source="local"` no mesmo manifest.

### 2. Currículo de raciocínio e diálogos

```powershell
py run_curriculum.py
# opcional: --exercicios 20000 --dialogos 4000 --seed 99
#           --saida data/curriculo.txt --saida-dialogo data/dialogo.txt
```

- `data/curriculo.txt`: exercícios com passo a passo em 12 tipos
  (adição/subtração por decomposição, multiplicação distributiva, divisão
  verificada, parênteses/ordem de operações, duas e três etapas,
  sequência aritmética e geométrica, comparação justificada, porcentagem
  simples e silogismo).
- `data/dialogo.txt`: conversas sintéticas variadas em pt-BR para o
  formato de chat: abertura da Maria, cumprimentos, identidade,
  capacidades, estado emocional, aprendizagem, troca de nomes,
  agradecimento, despedida, múltiplos turnos, explicações passo a passo
  e tarefas no formato `Usuário: Problema: ... / Maria: ...`.
- O currículo e os diálogos entram **somente no treino** (5% e 3% do
  volume de caracteres do acervo, repetidos até a proporção); a validação
  continua sendo Wikipedia pura e a prova de raciocínio nunca é usada no
  treino.

### 3. Treino V4

```powershell
py run_v4.py --preset leve                       # smoke test
py run_v4.py --preset metade                     # metade da VRAM/threads
py run_v4.py --preset metade --checkpoint data/checkpoint-metade.pt --manter-corpo
py run_v4.py --preset metade --sem-dialogo       # sem misturar diálogos
py run_v4.py --preset metade --sem-prova         # pula a prova final
py run_v4.py --preset metade --novo              # ignora checkpoint salvo
```

- O corpus é tokenizado em blocos com cache em disco
  (`data/corpus-tokens-<vocab>.pt` + `.meta.json`, selado por tamanho do
  acervo e fingerprint do tokenizer); enquanto nada mudar, o treino carrega
  o cache direto em vez de retokenizar centenas de milhões de caracteres.
- O checkpoint guarda pesos, genoma, passos acumulados, `tokenizer_chars`,
  `val_loss`, origem e repetições de currículo/diálogo. A próxima rodada
  retoma de onde parou se genoma e tokenizer forem compatíveis.
- Se o acervo crescer 50% além do último treino do tokenizer, ele é
  retreinado e o embedding/head do checkpoint são transplantados pelos
  tokens com os mesmos bytes (o tokenizer antigo fica em
  `data/tokenizer-<vocab>.old.json`).
- O melhor ponto de validação é preservado (não o estado sobreajustado),
  com parada antecipada. No fim roda a prova de raciocínio de 200 questões
  (50% é chute entre duas alternativas) e imprime uma amostra de texto e
  de conversa.

### 4. Experiência própria (STaR)

```powershell
py run_experience.py --preset metade --checkpoint data/checkpoint-metade.pt
py run_experience.py --preset metade --checkpoint data/checkpoint-metade.pt --formato direto
# --rodadas 5 --problemas 40 --tentativas 8 --atualizacoes 30
```

- A Maria tenta problemas novos várias vezes com amostragem por
  temperatura; um verificador determinístico confere a resposta final e
  só as resoluções **que ela mesma acertou** viram treino.
- 11 tipos de problema e dificuldade adaptativa de 0 a 4 (zona de
  desenvolvimento proximal); no nível 0 entram os 6 tipos de entrada.
- O loop usa mini-lotes, replay buffer de resoluções verificadas e
  registra no `data/diario-experiencia.json` dificuldade, acertos por
  tipo, formato, loss e tamanho do replay.
- O formato padrão é diálogo (`Usuário: Problema: ...\nMaria: ...`), o
  mesmo do chat; `--formato direto` usa `Problema: ...\nResposta: ...`.
- Uma sonda da prova de raciocínio roda antes e depois da rodada; por padrão,
  os pesos atualizados voltam ao checkpoint de origem (gravação atômica).
  `--saida` permite criar deliberadamente outro checkpoint.

### 5. Formação de diálogo (SFT)

```powershell
py run_dialogue.py --preset metade --checkpoint data/checkpoint-metade.pt
# --passos 400 --exemplos 4000 --batch 16 --taxa ...
```

- Treino supervisionado nas conversas de `dialogue.py`, com a perda
  calculada **somente nos turnos da Maria** (linhas do Usuário recebem
  máscara `-100`).
- Split automático de treino/validação (10% das conversas), warmup,
  cosine decay, clipping de gradiente e seleção do melhor estado por
  validação a cada bloco de passos.
- O checkpoint selecionado é atualizado atomicamente por padrão; use
  `--saida` apenas para criar uma ramificação explícita. Ao final testa
  respostas para abertura (`Maria:`), saudação,
  identidade, capacidades e tarefas em formato de diálogo; salva o diário
  em `data/diario-dialogo.json`.

### Modo aula assíncrono

A interface executa as chamadas de ensino e correção em segundo plano,
mostra o andamento sem manter a requisição HTTP aberta e aplica uma pausa
configurável entre chamadas Gemini (10 segundos por padrão). A trilha
avança automaticamente após aprovação e integra aulas/avaliações anteriores
ao contexto dos níveis seguintes; em caso de reprovação, pausa para revisão.
O histórico vale para a sessão atual e não faz fine-tuning automático dos
pesos do Transformer.

### 6. Primeira etapa de compreensão semântica

A camada beta é um módulo simbólico pequeno e inspecionável, acoplado ao
chat, sem alterar o Transformer nem os mecanismos de genoma, experiência
ou evolução. Um grafo de conceitos e relações permite herança com
exceções, aprendizado/correção episódica, memória reconstruída do
histórico, classificação de intenção, composição de relações e abstenção
quando não há evidência. No chat local, **Camada semântica beta** vem
ativada por padrão; desmarque-a para comparar com a geração original.
Perguntas fora do escopo semântico recorrem ao checkpoint carregado.

O currículo opcional ensina a superfície de resposta; a saída padrão é
um checkpoint separado e com backup antes de sobrescrita (o `--saida`
pode apontar para o próprio checkpoint de origem — é o que a interface
faz na etapa de semântica do fluxo de prática):

```powershell
py run_semantic.py --checkpoint data/checkpoint-dialogo.pt
py run_semantic_eval.py --pular-lm
py run_semantic_eval.py --apenas-base --checkpoint-base data/checkpoint-dialogo.pt
py run_semantic_eval.py --checkpoint-base data/checkpoint-dialogo.pt --checkpoint-semantico data/checkpoint-semantico.pt
```

O avaliador compara o Transformer base, o Transformer após SFT e cada um
com o agente semântico em 83 casos reservados, além de intenções em
paráfrases held-out. O SFT exclui turnos do benchmark, e os diálogos de
validação são distintos dos de treino; os conceitos inventados da prova
não aparecem no currículo. A métrica principal é acerto verificável por
caso/categoria, não a loss. A camada é uma primeira etapa experimental:
seu conhecimento explícito é limitado à ontologia e às relações
ensinadas, não prova compreensão geral.

### Habilidades locais (primeira versão)

As habilidades ficam em `src/genoma_llm/skills/`, independentes do
Transformer e chamadas pelo roteador cognitivo. O chat tenta primeiro a
memória semântica; operações matemáticas reconhecidas vão para a
habilidade determinística de matemática, e perguntas factuais sem
evidência semântica consultam o acervo local. Sem resultado local, a
Maria recorre ao Transformer já carregado. Cada resposta informa sua rota
e, quando aplicável, os passos ou fontes usados.

- **Matemática**: aritmética com parênteses, porcentagem e equações
  lineares simples; a avaliação de expressões usa uma lista permitida de
  operações, nunca `eval` nem execução de código do usuário.
- **Pesquisa**: busca no manifest e nos arquivos de `data/wiki/`, com
  trechos e citação de título, fonte, URL e licença disponíveis.
- **Programação e organização**: aparecem como em desenvolvimento; ainda
  não são anunciadas como executáveis.
- **Métricas**: execuções, resultados e histórico ficam em
  `data/skills/metrics.json` (local e ignorado pelo Git). A taxa observada
  mede execuções bem-sucedidas (para pesquisa, recuperação com fonte), não
  correção factual em avaliação independente. Com menos de 10 execuções o
  nível fica “em desenvolvimento”; 10 execuções e 85% de sucesso geram
  somente uma estimativa de domínio, não uma prova de generalização.

Na interface local, a área **Habilidades locais** permite executar
matemática e pesquisa sem iniciar o modelo e consultar o histórico. O
chat também as aciona automaticamente com a camada semântica ligada. Para
adicionar uma habilidade executável:

1. Implemente `Skill.run(text) -> SkillResult` em um módulo de
   `src/genoma_llm/skills/`.
2. Descreva o identificador, capacidades, requisitos e exemplos em um
   `SkillSpec`, e registre a implementação em `build_default_catalog()`.
3. Valide entrada e saída, forneça evidências verificáveis e acrescente
   testes focados em `tests/`.
4. Adicione a regra de roteamento somente se a intenção e as condições de
   uso estiverem bem definidas; o teste manual pela interface não depende
   de alterar o Transformer.

Fora do modo aula Gemini, a aplicação usa somente execução e recuperação
locais; a aquisição automática de código para habilidades ainda não está
habilitada. As métricas das habilidades também não são convertidas em
fitness genético: como
essas duas habilidades são código determinístico independente do genoma,
isso não mediria uma melhoria neural. A evolução existente continua
mantendo a prova de raciocínio com sementes novas e agora também treina
cada candidato com o currículo SFT semântico e o avalia em casos reservados
do benchmark semântico. A seleção mede a resposta do próprio organismo,
não o resultado da camada semântica determinística; os registros de uso
das habilidades continuam separados do treino.

## Interface local

```powershell
py run_ui.py
```

Abra `http://127.0.0.1:8765`. A interface escuta apenas em `127.0.0.1` e
organiza o trabalho em passos:

- **Passo 1 · Adquirir acervo**: mostra total de textos, caracteres,
  fontes e últimas leituras do manifest, e oferece:
  - dump oficial da Wikipedia PT (`run_dump.py`, limite em milhões de
    caracteres; retoma o download se o arquivo estiver incompleto);
  - curadoria Wikimedia (Wikipedia, Wikisource ou Wikilivros);
  - livros de domínio público do Project Gutenberg;
  - títulos específicos ou busca livre;
  - importação de arquivo local com título, licença e autor;
- **Passos 2 a 5**: gerar currículo + diálogos, treinar/continuar um
  checkpoint preservando o genoma, rodar experiência STaR e ensinar
  diálogo (SFT);
- **Opcional · genoma**: evoluir um candidato sem alterar o checkpoint
  já treinado;
- escolher o checkpoint de origem de cada etapa; treino, experiência e
  diálogo respeitam o corpo escolhido e gravam checkpoints próprios;
- iniciar qualquer checkpoint disponível para conversar, acompanhar o
  log real dos scripts e ver o gráfico de atividade média por camada;
- **Deixar a Maria iniciar**: botão no chat que envia `start: true` e
  pede uma abertura (`Maria:`); também há sugestões clicáveis de
  mensagens (saudação, nome, capacidades, conta simples, agradecimento).

### Modo aula com Gemini

No topo da interface, informe uma chave da Gemini API, o tema, o modelo e o
nível desejado e inicialize um checkpoint local da Maria. O Gemini monta a
aula progressiva; a própria Maria responde às cinco questões usando esse
checkpoint, e o Gemini corrige as respostas. Só libera o próximo nível com
pelo menos 80%; abaixo disso, a aula seguinte reforça os pontos que precisam
de revisão. O modelo principal é `gemini-3.5-flash-lite`, seguido por
`gemini-3.1-flash-lite` e `gemini-2.5-flash-lite` como fallbacks. O
identificador principal pode ser trocado por outro modelo Gemini habilitado
para a sua chave; a cadeia de fallback permanece ativa.

A chave permanece somente na memória do servidor durante a sessão, não é
gravada em arquivo nem incluída nos logs, e é removida ao encerrar a aula ou
o servidor. As chamadas usam `store=false`; o tema, o conteúdo da aula, as
respostas geradas pela Maria e, quando encontrados, trechos e citações do
acervo local são enviados ao Google para gerar e corrigir as aulas. O avanço
entre níveis e a adaptação às respostas valem para a sessão ativa; a avaliação
aprovada também faz fine-tuning local com o material verificado e atualiza,
atomicamente, o mesmo checkpoint ativo. A interface detecta automaticamente
se o modelo carregado é V4 ou V5 e aplica o caminho de treinamento compatível;
as arquiteturas e seus tensores nunca são mesclados entre versões.

O chat usa o formato `Usuário: ...\nMaria:` e aceita português natural,
sem forçar o prefixo `Problema:`; tarefas de matemática podem ser
escritas como pergunta comum. Enquanto há treino em execução o chat fica
pausado. O gráfico de ativações é um proxy experimental (média de
`|ativação|` na saída de cada bloco), não uma leitura direta dos pesos
sinápticos.

## Estrutura

```
src/genoma_llm/
  genome.py, develop.py, model.py, data.py, experiment.py   # v1
  corpus_v2.py, fast_model.py, experiment_v2.py             # v2
  cppn.py, experiment_local.py, experiment_v3.py            # v3 / escala
  torch_model.py, transformer_genome.py                     # V4 (transformer)
  genome_v5.py, organism.py, organism_torch.py              # V5 (MoE/crescimento)
  cppn_v5.py, apoptosis.py, generation.py                   # CPPN init, poda, KV cache
  bpe.py                                                    # tokenizer BPE byte-level
  wiki_forager.py, sources.py, catalog.py, dump_importer.py # acervo e procedência
  corpus_cache.py                                           # cache de tokenização
  reasoning.py                                              # prova intocada
  curriculum.py, dialogue.py                                # aula e conversa
  experience.py                                             # tarefas STaR
  semantic_*.py                                              # grafo, agente e benchmark beta
  skill_router.py, skills/                                    # habilidades e roteamento local
  dashboard.py                                              # servidor local
ui/index.html                                               # interface local
run_experiment.py, run_experiment_v2.py, run_local.py, run_v3.py
run_forage.py, run_dump.py, run_curriculum.py, run_v4.py
run_semantic.py, run_semantic_eval.py
run_experience.py, run_dialogue.py, run_evolve.py, run_ui.py
run_v5.py, run_grow.py, run_grow_train.py, run_evolve_v5.py, run_prune.py
tests/                                                      # unittest + verificações
data/corpus.txt                                             # único dado versionado
```

Os demais arquivos em `data/` (acervo, tokenizer, checkpoints, currículo,
diálogos e diários) são locais e ignorados pelo `.gitignore`.

## Histórico curto: v1, v2 e v3

- **v1** (`RESULTS.md`): MLP de caracteres com genoma de 12 genes e
  orçamento em 4–64 KiB; mostra que o desenvolvimento funciona e que
  memória não é inteligência sem dados.
- **v2** (`RESULTS_V2.md`): corpus sintético ~130× maior, contexto 16–64
  caracteres e treino com Adam; o preset `metade` escala de 16 KiB a
  16 MiB em CPU/GPU (`RESULTS_LOCAL_RTX5060.md`).
- **v3** (`RESULTS_V3.md`, `RESULTS_V3_RTX5060.md`): genoma CPPN gera os
  pesos; na escala testada o CPPN-init vence o init aleatório até 4 MiB,
  mas perde em 16 MiB — o genoma bom define a forma e o gradiente escreve
  os pesos.

## Limitações e próximos passos

- A Maria é uma rede pequena (16,6 milhões de parâmetros) treinada em
  português; respostas factuais ainda dependem do que foi aprendido no
  acervo e do estágio de treino, não são garantidas.
- O currículo ensina o **formato** e as operações; a prova de raciocínio
  mede generalização em questões novas e deve continuar fora do treino.
- O diário e os checkpoints derivados antigos refletem rodadas
  anteriores; o próximo passo é rodar as novas versões de currículo,
  experiência e diálogo no corpo principal e comparar validação, prova e
  qualidade de conversa antes/depois.
- Planejamento detalhado e medições em aberto ficam em
  [GROWTH.md](GROWTH.md).

## Licença

MIT. Veja [LICENSE](LICENSE).
