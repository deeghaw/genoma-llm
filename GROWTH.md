# Estado atual e plano da Maria

Atualizado em 2026-12-16. O foco é desenvolver, treinar e acumular
experiência **no mesmo corpo**, mantendo as mudanças de genoma explícitas.
Os dados locais em `data/` são ignorados pelo Git.

## Estado verificado

- **Corpo principal**: `data/checkpoint-metade.pt`.
  - **16.568.827 parâmetros** no `state_dict`; vocabulário de **4.096** tokens.
  - **5.900 passos acumulados**; preset `metade`.
  - Forma reconstruída: 3 camadas, `d_model=640`, 10 cabeças, contexto 512,
    FFN de 1.577 unidades; estimativa de 6.651 neurônios ocultos.
- **Tokenizer**: `data/tokenizer-4096.json` treinado em **653.219.570**
  caracteres (`tokenizer-4096.meta.json`); existe uma cópia antiga em
  `data/tokenizer-4096.old.json`.
- **Acervo local** (`data/wiki/`): **99.654 textos** e ~**661,8 milhões de
  caracteres** em `corpus_text()` (a soma do manifest é 661.602.416; os
  separadores entre arquivos somam o restante).
  - 99.616 textos legados da Wikipedia em português (formato de manifest
    antigo sem campo `source`; o forrageador os trata como
    `pt.wikipedia.org`).
  - 23 livros de domínio público do Project Gutenberg importados
    (`source="gutenberg.org"`, com autor e licença de domínio público).
  - 15 artigos curados da Wikipedia adicionados recentemente
    (`source="pt.wikipedia.org"`, CC BY-SA 4.0).
  - O acervo cresceu ~1,3% desde o treino do tokenizer — abaixo do limiar
    de 50% que dispara retreinamento; na próxima rodada o tokenizer atual
    deve ser carregado normalmente.
- **Genoma evoluído**: `data/genome-evoluido.json` tem fitness **5,1398**,
  mas seu genoma **não corresponde** ao genoma do checkpoint. Não trate o
  candidato evoluído como se já fosse o corpo treinado.
- **Checkpoints derivados**: `data/checkpoint-experiencia.pt` e
  `data/checkpoint-dialogo.pt` existem para o mesmo genoma/vocabulário.
  O `data/diario-experiencia.json` antigo tem 20 rodadas, todas na
  dificuldade 0, com 7–33 acertos em 100. Esses arquivos precedem as
  melhorias novas de experiência/diálogo e devem ser retreinados quando
  for medir o efeito delas.
- **Dados versionados**: apenas `data/corpus.txt` (v1). Todo o resto em
  `data/` fica fora do Git.

O contador de neurônios da interface é uma estimativa (largura residual
mais FFN por camada). O gráfico de atividade registra, em cada token
gerado, a média do valor absoluto das ativações na saída de cada bloco
sobre o contexto processado; não é uma leitura direta dos pesos
sinápticos.

## Novidades implementadas no código

- **Acervo multi-fonte**: `wiki_forager.py` aceita Wikipedia, Wikisource
  e Wikilivros em português, além de importação local; o manifest registra
  `source`, `license`, `author`, `url`, `retrieved_at` e a data de coleta.
  `catalog.py` tem categorias, títulos fundamentais e catálogo
  Gutenberg; `sources.py` baixa/importa livros (com `curl` como fallback)
  e limpa o cabeçalho/rodapé legal; `run_forage.py` ganhou `--curadoria`,
  `--gutenberg`, `--arquivo`, `--fonte` e `--titulos`.
- **Currículo**: 12 tipos de exercício com passo a passo; `run_curriculum.py`
  também gera `data/dialogo.txt`.
- **Diálogo**: `dialogue.py` gera conversas variadas (inclusive a Maria
  iniciando, múltiplos turnos e tarefas); `run_dialogue.py` faz SFT com
  máscara de loss só nos turnos da Maria, split de validação e sondas de
  abertura/identidade/capacidades.
- **Experiência**: 11 tipos de problema, dificuldade 0–4, formato
  `dialogo` (padrão) ou `direto`, mini-lotes, replay buffer e diário
  ampliado.
- **Treino V4**: tokenização em blocos com cache em disco
  (`corpus_cache.py`), mistura de 5% currículo e 3% diálogo apenas no
  treino, validação Wikipedia pura, metadados de validação/origem no
  checkpoint e exemplo de conversa.
- **Interface**: reorganizada em passos (acervo → currículo → treino →
  experiência → diálogo → conversa), com painel de aquisição de acervo
  (dump, curadoria Wikimedia, Gutenberg, títulos/busca e arquivo local),
  resumo do manifest, chat sem prefixo forçado `Problema:`, suporte a
  `start: true` (botão **Deixar a Maria iniciar**) e sugestões de mensagens.
- **Testes**: 55 testes passando com `py -m unittest discover -s tests -v`.

## Operar pela interface

```powershell
py run_ui.py
```

Abra `http://127.0.0.1:8765`. A interface local permite:

1. Conferir o acervo e adquiri-lo pelo Passo 1: dump oficial da Wikipedia
   PT, curadoria Wikimedia, livros do Gutenberg, títulos/busca livre ou
   arquivo local licenciado, com o manifest atualizado ao vivo.
2. Gerar currículo e diálogos (`data/curriculo.txt` e `data/dialogo.txt`).
3. Treinar/continuar um checkpoint, preservando o genoma desse corpo e
   misturando currículo/diálogos ao treino.
4. Rodar experiência verificada (STaR, formato diálogo por padrão) ou SFT
   de diálogo a partir do checkpoint escolhido.
5. Iniciar qualquer checkpoint disponível, conversar com a Maria, deixar
   que ela inicie a conversa e observar as ativações por camada.
6. Opcionalmente, evoluir e salvar um candidato de genoma no painel
   separado, sem alterar o checkpoint já treinado.

Só uma tarefa de script roda por vez. Treino, experiência e diálogo leem o
checkpoint escolhido; experiência e diálogo gravam em checkpoints próprios
(`checkpoint-experiencia.pt` e `checkpoint-dialogo.pt`). Escolher o próprio
checkpoint de saída como origem significa atualizá-lo.

## Fluxo recomendado

1. **Encher o acervo**: se `data/wiki/` estiver vazio, use o Passo 1 da
   interface (dump oficial, curadoria, Gutenberg ou arquivo local) e
   confira textos, caracteres e fontes no resumo do manifest.
2. **Fixar o corpo**: selecione `checkpoint-metade.pt` e continue o treino.
   O modo de continuação preserva o genoma do checkpoint, mesmo que
   `genome-evoluido.json` tenha mudado.
3. **Ensinar**: rode `py run_curriculum.py` (por padrão, 20.000 exercícios
   e 4.000 conversas). Rode o treino para misturá-los ao acervo; o currículo
   entra no treino, não na prova de raciocínio.
4. **Acumular experiência**: rode a experiência com esse corpo. Ela tenta
   problemas novos, adapta a dificuldade 0–4, usa replay e salva em
   `checkpoint-experiencia.pt`; a sonda da prova roda antes e depois.
5. **Preparar conversa**: rode o SFT de diálogo no checkpoint desejado; o
   resultado é `checkpoint-dialogo.pt`. Inicie esse checkpoint para o chat
   final e teste também o botão de abertura da Maria.
6. **Evoluir só quando quiser trocar de geração**: a evolução altera o
   genoma candidato, mas não reescreve checkpoints. Para testar um corpo
   novo sem perder o antigo, use outro checkpoint de origem.

Comandos equivalentes por CLI:

```powershell
py run_forage.py --curadoria --limite 20
py run_forage.py --gutenberg --limite 5
py run_curriculum.py
py run_v4.py --preset metade --checkpoint data/checkpoint-metade.pt --manter-corpo
py run_experience.py --preset metade --checkpoint data/checkpoint-metade.pt
py run_dialogue.py --preset metade --checkpoint data/checkpoint-metade.pt --exemplos 4000 --passos 400
py run_ui.py
```

O `run_v4.py` vai tokenizar o acervo novo na primeira vez e guardar o cache
em `data/corpus-tokens-4096.pt` (com metadados ao lado); as rodadas
seguintes carregam o cache enquanto acervo e tokenizer não mudarem.

## Próximas medições

- Comparar perda de validação (Wikipedia pura) e prova de raciocínio
  antes/depois de currículo, experiência e diálogo; não inferir melhora
  apenas pelo tamanho do corpo ou pela perda de treino.
- Avaliar respostas de conversa nos quatro eixos das sondas: abertura da
  Maria, saudação/identidade, capacidades e tarefa Matemática.
- Acompanhar o diário novo de experiência: evolução da dificuldade
  (0 → 4), acertos por tipo, uso do replay e loss final.
- Expandir o acervo aos poucos (curadoria, Gutenberg, arquivos locais
  licenciados) mantendo procedência no manifest; ficar atento ao limiar de
  retreinamento do tokenizer e ao transplante de memória.
- Só aumentar o corpo (`crescimento`, 128 MiB) depois de validar a
  aprendizagem com dados proporcionais.
- Manter a prova de 200 questões fora do treino; a evolução usa fitness de
  perda de validação menos `1,5 × nota da prova` por padrão.
