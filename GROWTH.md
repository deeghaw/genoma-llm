# Estado atual e plano da Maria

Atualizado em 2026-12-16. O foco daqui em diante é desenvolver, treinar e
acumular experiência **no mesmo corpo**, mantendo as mudanças de genoma
explícitas.

## Estado verificado

- Checkpoint disponível: `data/checkpoint-metade.pt`.
- O checkpoint contém **16.568.827 parâmetros treináveis**, vocabulário de
  4.096 tokens e **3.000 passos acumulados**.
- Forma reconstruída do checkpoint: 3 camadas, `d_model=640`, contexto 512
  e FFN de 1.577 unidades; estimativa de 6.651 neurônios ocultos.
- O tokenizer desse corpo foi treinado em um acervo de 353.101.032 caracteres.
- `data/genome-evoluido.json` contém um candidato posterior (fitness
  5,393), mas seu genoma **não corresponde** ao genoma guardado no checkpoint.
  Portanto, não trate o candidato evoluído como se já fosse o corpo treinado.
- Checkpoints, tokenizer e dados de `data/` são locais e ignorados pelo Git.

O contador de neurônios da interface é uma estimativa (largura residual mais
FFN por camada). O gráfico de atividade registra, em cada token gerado, a
média do valor absoluto das ativações na saída de cada bloco sobre o contexto
processado; não é uma leitura direta dos pesos sinápticos.

## Operar pela interface

```powershell
py run_ui.py
```

Abra `http://127.0.0.1:8765`. A interface local permite:

1. Evoluir e salvar um candidato de genoma.
2. Gerar o currículo em `data/curriculo.txt`.
3. Treinar/continuar um checkpoint e preservar o genoma desse corpo.
4. Rodar experiência verificada ou ajuste de diálogo a partir do checkpoint
   escolhido.
5. Iniciar qualquer checkpoint disponível, conversar com a Maria e observar
   as ativações por camada.

Só uma tarefa de script roda por vez. Treino, experiência e diálogo leem o
checkpoint escolhido; as etapas de experiência e diálogo gravam seus
resultados em checkpoints próprios. Escolher o próprio checkpoint de saída
como origem significa atualizá-lo.

## Fluxo recomendado

1. **Fixar o corpo:** selecione `checkpoint-metade.pt` e continue o treino pela
   interface. O modo de continuação preserva o genoma do checkpoint, mesmo que
   `genome-evoluido.json` tenha mudado.
2. **Ensinar:** gere o currículo e rode o treino com o checkpoint escolhido.
   O currículo entra no treino, não na prova de raciocínio.
3. **Acumular experiência:** rode a experiência com esse corpo; ela salva em
   `checkpoint-experiencia.pt`. Para continuar o mesmo organismo, selecione
   esse arquivo na próxima etapa de treino.
4. **Preparar conversa:** opcionalmente rode o ajuste de diálogo no checkpoint
   desejado; o resultado é `checkpoint-dialogo.pt`. Inicie esse checkpoint
   para o chat final.
5. **Evoluir só quando quiser trocar de geração:** a evolução altera o genoma
   candidato, mas não reescreve checkpoints. Para testar o novo corpo sem
   perder o antigo, use um checkpoint de origem separado.

Também é possível operar por CLI:

```powershell
py run_curriculum.py
py run_v4.py --preset metade --checkpoint data/checkpoint-metade.pt --manter-corpo
py run_experience.py --preset metade --checkpoint data/checkpoint-metade.pt
py run_dialogue.py --preset metade --checkpoint data/checkpoint-experiencia.pt
```

## Próximas medições

- Comparar perda de validação e prova de raciocínio antes/depois de currículo
  e experiência; não inferir melhora apenas pelo tamanho do corpo.
- Registrar a procedência do checkpoint escolhido em cada rodada.
- Aumentar o corpo (`crescimento`, 128 MiB) só depois de validar a aprendizagem
  com dados proporcionais.
- Manter a prova de 200 questões fora do treino; evolução usa fitness de perda
  de validação menos `1,5 × nota da prova` por padrão.
