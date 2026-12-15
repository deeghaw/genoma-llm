# Resultados locais — preset leve (semente 1)

- Backend: CPU (numpy)
- Corpus: 200191 caracteres de treino, 24300 de validacao
- Genoma: 48 bytes; loss do acaso: 3.296

| Orcamento | Modelo | Contexto | Parametros | Loss val | Perplexidade | Tempo |
|---|---|---|---|---|---|---|
| 16 KiB | baseline fixa (a mao) | 24 | 3827 | 2.156 | 8.64 | 1s |
| 16 KiB | genoma evoluido | 30 | 4052 | 1.963 | 7.12 | 4s |
| 64 KiB | baseline fixa (a mao) | 24 | 16139 | 1.878 | 6.54 | 3s |
| 64 KiB | genoma evoluido | 30 | 16225 | 1.746 | 5.73 | 17s |
| 256 KiB | baseline fixa (a mao) | 24 | 65073 | 1.777 | 5.91 | 10s |
| 256 KiB | genoma aleatorio | 52 | 65188 | 1.802 | 6.06 | 14s |
| 256 KiB | genoma evoluido | 30 | 65352 | 1.617 | 5.04 | 69s |

## Veredito

- **SIM** — aprende melhor que acaso
- **SIM** — escala com memoria
- **SIM** — escala monotona
- **SIM** — bate baseline no maior orcamento
- **SIM** — evolucao melhorou o genoma

## Amostra gerada

> maria vive em curitiba e trabalha como professora. tas dlonar ande o do curmaia, coros entiga nha como fobriste do intir io jento. nu ginda mepa de o o vivinho perro do mespera dio crmocar menha doumar, parno pes ecilo um pertanhai co cuminho ndo ichedo perqui volhe do 
