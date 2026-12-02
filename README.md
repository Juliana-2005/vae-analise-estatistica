# Amostragem latente em autoencoders variacionais

Projeto de Modelos Generativos para Imagens — UFMG.

Investigação fatorial de quatro famílias e seis variâncias em MNIST, Fashion-MNIST e EMNIST Balanced. Dez treinamentos por dataset, três sementes de geração e 10.000 imagens por condição/repetição.

## Reprodução
Abra os notebooks no Google Colab com GPU. Execute MNIST, Fashion-MNIST e EMNIST separadamente. O notebook de comparação solicita o ZIP do MNIST (`resultados_v7.zip`); a consolidação solicita os ZIPs originais. Os notebooks preservam os nomes de saída utilizados na execução. Os CSVs já exportados estão em `resultados/`; os checkpoints não estão neste pacote.

## Resultados
| dataset         | family   |   variance |   baseline |   best |   reduction_pct |
|:----------------|:---------|-----------:|-----------:|-------:|----------------:|
| MNIST           | Student  |       9    |     373.8  | 185.12 |           50.48 |
| Fashion-MNIST   | Uniforme |       4    |     206.02 |  95.35 |           53.72 |
| EMNIST Balanced | Normal   |       6.25 |     480.91 | 195.63 |           59.32 |

FCD é específico ao classificador de cada dataset. Os rankings são descritivos; os testes usam dez modelos, não imagens como réplicas. A redução do FCD não implica melhoria visual universal.

## Referências
- Kingma & Welling, Auto-Encoding Variational Bayes, ICLR 2014: https://arxiv.org/abs/1312.6114
- PyTorch examples, código público comparado: https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/vae/main.py
