# Influência da Família de Distribuição e da Variância Latente no Desempenho Generativo de Autoencoders Variacionais: Uma Análise Estatística Multifatorial

**Autora:** Juliana Mendes Alves Pereira  
**Instituição:** Universidade Federal de Minas Gerais (UFMG)  
**Curso:** Especialização em Ciência de Dados  
**Disciplina:** Modelos Generativos para Imagens — 2026
**Professor:** Erickson R. Nascimento
**Monitor:** João Pedro Moreira Ferreira

## 1. Contextualização e objetivo

Este projeto investiga se alterações exclusivamente na distribuição de amostragem do espaço latente de um Autoencoder Variacional (VAE) podem melhorar seu desempenho generativo segundo métricas quantitativas, sem retreinamento ou alteração dos pesos do modelo.

A fundamentação é o artigo *Auto-Encoding Variational Bayes*, de Kingma e Welling (ICLR, 2014). O trabalho constitui uma implementação independente e uma extensão experimental de caráter estatístico, não uma reprodução integral dos experimentos do artigo.

Os objetivos específicos são avaliar os efeitos da família de distribuição, da variância latente e da interação entre esses fatores; comparar os resultados em três bases de imagens; e contextualizar os resultados por meio de uma implementação pública do VAE em PyTorch.

## 2. Evolução metodológica

O desenvolvimento ocorreu de forma incremental. As versões preliminares documentam as decisões que levaram ao protocolo definitivo.

| Etapa | Notebook | Evolução |
|---|---|---|
| Inicial | `VAE_amostragem_estatistica.ipynb` | Intervenção na variância latente a partir do exemplo público do PyTorch, mantendo pesos fixos. |
| V4 | `VAE_V4_amostragem.ipynb` | Três treinamentos independentes, três sementes de geração, três temperaturas e avaliação quantitativa com classificador. |
| V5 | `VAE_V5_artigo_original.ipynb` | Implementação independente fundamentada no artigo original; avaliação com 64 características e análise descritiva pareada. |
| V6 | `VAE_V6.ipynb` | Inclusão de quatro famílias de distribuições em um planejamento fatorial 4 × 3, com três modelos independentes. |
| V7 | `VAE_MNIST.ipynb` | Ampliação para seis variâncias e dez modelos independentes; testes de permutação, intervalos de confiança e correção de Holm. |
| Final | `VAE_fashion.ipynb`, `VAE_emnist.ipynb` | Extensão do protocolo V7 a outras bases, comparação pública e consolidação dos resultados. |

O notebook `VAE_MNIST.ipynb` corresponde à versão V7 executada (originalmente denominada `VAE_MINIST.ipynb`). O nome `resultados_v7.zip` foi preservado para manter a compatibilidade com os notebooks posteriores.

Os experimentos definitivos não reutilizam pesos nem resultados das versões preliminares. Não é necessário executar as versões anteriores para reproduzir os resultados finais.

## 3. Fundamentação e implementação

Durante o treinamento, utiliza-se prior Normal padrão, posterior gaussiana diagonal e a função de perda correspondente ao negativo do ELBO, composta pela entropia cruzada binária (BCE) e pela divergência KL analítica.

| Parâmetro | Configuração |
|---|---|
| Arquitetura | MLP, 500 unidades ocultas |
| Ativação oculta | Tanh |
| Dimensão latente | 20 |
| Otimizador | Adagrad |
| Taxa de aprendizagem | 0,02 |
| Tamanho do lote | 100 |
| Épocas | 10 |

Na geração, utiliza-se a média condicional produzida pelo decoder, sem sorteio Bernoulli dos pixels. A intervenção não altera o encoder, o decoder ou a função de perda.

## 4. Intervenção estatística

A geração convencional utiliza $z \sim N(0,I)$. Neste trabalho, utiliza-se:

$$z = \tau\varepsilon_F,\qquad E[\varepsilon_F]=0,\qquad \operatorname{Var}(\varepsilon_F)=1.$$

As componentes são independentes e a covariância de $z$ é $\tau^2 I$.

| Família | Distribuição padronizada |
|---|---|
| Normal | $N(0,1)$ |
| Uniforme | $U(-\sqrt{3},\sqrt{3})$ |
| Laplace | Localização 0 e escala $1/\sqrt{2}$ |
| t de Student | 5 graus de liberdade, multiplicada por $\sqrt{3/5}$ |

Variâncias avaliadas: **0,25; 1; 2,25; 4; 6,25; 9**. A referência (baseline) é a Normal com variância 1. A padronização permite distinguir o efeito da dispersão do efeito da forma das distribuições. Números aleatórios comuns são transformados pelas funções quantis das famílias para favorecer comparações pareadas.

## 5. Bases de dados

| Base | Conteúdo | Classes |
|---|---|---:|
| MNIST | Dígitos manuscritos | 10 |
| Fashion-MNIST | Roupas, calçados e acessórios | 10 |
| EMNIST Balanced | Letras e dígitos manuscritos | 47 |

Todas as bases utilizam imagens monocromáticas de 28 × 28 pixels. A orientação das imagens EMNIST é corrigida no pré-processamento.

## 6. Planejamento experimental e análise estatística

Para cada base, foram utilizados dez treinamentos independentes, quatro famílias, seis variâncias, três sementes de geração e 10.000 imagens por repetição.

- 24 condições por modelo;
- 720 registros experimentais por base;
- 7,2 milhões de imagens geradas por base;
- **21,6 milhões de imagens no experimento principal**, sem contar o comparador público.

A unidade experimental independente é o modelo treinado (n = 10 por base), e não cada imagem gerada. As três sementes são agregadas dentro de cada modelo.

A análise inclui estatísticas descritivas, intervalos de confiança t de 95% pontuais, testes globais de permutação por inversão de sinais (sob hipótese de simetria conjunta dos contrastes), contrastes pareados e correção de Holm para comparações múltiplas. A variância é tratada como fator categórico.

## 7. Métricas de avaliação

A métrica principal é a **FCD (distância de Fréchet em características de um classificador)**, calculada a partir das médias e covariâncias de representações de 64 dimensões de imagens reais e geradas. Valores menores indicam maior proximidade nesse espaço de características.

Um classificador CNN específico para cada base é treinado com dados reais de treinamento e avaliado no conjunto de teste. Ele permanece fixo durante as comparações e não participa da geração.

As métricas complementares incluem confiança do classificador, entropia das classes previstas, variância média por pixel, fração de intensidades intermediárias, tempo de decodificação e estatísticas latentes. Confiança não equivale à acurácia das imagens geradas; dispersão por pixel não equivale à diversidade semântica. A FCD não é a FID convencional baseada na Inception.

## 8. Resultados principais

| Base | Melhor família observada | Variância | FCD baseline | Menor FCD média | Redução |
|---|---|---:|---:|---:|---:|
| MNIST | Student | 9 | 373,80 | 185,12 | 50,48% |
| Fashion-MNIST | Uniforme | 4 | 206,02 | 95,35 | 53,72% |
| EMNIST Balanced | Normal | 6,25 | 480,91 | 195,63 | 59,32% |

Os testes globais indicaram efeitos de família, variância e interação nas três bases, com valores de p ajustados inferiores a 0,01. A Uniforme apresentou FCD menor que a Normal nas variâncias 1 e 2,25 nas três bases; em variâncias elevadas, esse comportamento se inverteu no MNIST e no EMNIST.

Os valores absolutos de FCD não são diretamente comparáveis entre bases, pois dependem de classificadores distintos. As reduções são calculadas em relação ao baseline de cada base. A seleção da melhor condição observada é descritiva e não estabelece um ótimo global.

A inspeção visual mostrou que maior dispersão pode aumentar o contraste, mas também produzir artefatos e formas ambíguas. Uma redução de FCD não garante melhoria visual universal.

## 9. Comparação com a implementação pública

Foram realizados dez treinamentos adicionais no MNIST com o exemplo público de VAE do PyTorch, utilizando 400 unidades ocultas, ReLU e Adam.

| Configuração | FCD média |
|---|---:|
| Implementação própria — baseline | 373,80 |
| Implementação pública — baseline | 189,63 |
| Implementação própria — Student, variância 9 | 185,12 |

A intervenção aproximou o resultado da implementação própria ao do comparador público. A diferença observada não demonstra superioridade estatística nem permite atribuir efeitos isolados à arquitetura ou ao otimizador.

## 10. Organização do repositório

Estrutura proposta para a entrega:

```text
vae-analise-estatistica/
├── README.md
├── VAE_MNIST.ipynb
├── VAE_fashion.ipynb
├── VAE_emnist.ipynb
├── VAE_comparacao_publica.ipynb
├── VAE_consolidacao.ipynb
├── versoes_preliminares/
│   ├── VAE_amostragem_estatistica.ipynb
│   ├── VAE_V4_amostragem.ipynb
│   ├── VAE_V5_artigo_original.ipynb
│   └── VAE_V6.ipynb
├── resultados/
│   ├── consolidado.csv
│   ├── contrastes_consolidados.csv
│   ├── fcd_72_condicoes.csv
│   └── testes_recalculados.csv
├── figuras/
│   ├── comparativo_visual.png
│   └── fcd_relativo.png
└── documentacao/
    ├── Relatorio_VAE_Definitivo.pdf
    └── Apresentacao_VAE.pdf
```

## 11. Reprodução dos experimentos

Recomenda-se utilizar o Google Colab com GPU. Os notebooks utilizam Python, PyTorch, torchvision, NumPy, SciPy, pandas e Matplotlib.

1. Execute `VAE_MNIST.ipynb` para gerar `resultados_v7.zip`.
2. Execute `VAE_fashion.ipynb` para gerar `resultados_fashion.zip`.
3. Execute `VAE_emnist.ipynb` para gerar `resultados_emnist.zip`.
4. Execute `VAE_comparacao_publica.ipynb`, fornecendo `resultados_v7.zip` quando solicitado.
5. Execute `VAE_consolidacao.ipynb`, fornecendo os três ZIPs originais dos datasets.

Se os ZIPs originais já estiverem disponíveis, é possível utilizá-los nas etapas de comparação e consolidação sem repetir os treinamentos correspondentes. Os CSVs exportados permitem consultar os resultados consolidados sem executar os modelos novamente. Não é necessário armazenar todas as imagens geradas; os notebooks processam as imagens em lotes. Os checkpoints não integram o pacote de entrega consolidado.

## 12. Relatório e apresentação

O relatório acadêmico detalha a fundamentação, a metodologia, os resultados e as limitações do estudo.

- [Relatório final](documentacao/Relatorio_VAE_Definitivo.pdf)
- [Slides da apresentação](documentacao/Apresentacao_VAE.pdf)

### Vídeo de apresentação

O vídeo apresenta a fundamentação teórica, a metodologia experimental, os principais resultados e as conclusões do estudo.

<!-- Substituir pelo endereço definitivo do vídeo: [Assista à apresentação](URL_DO_VIDEO) -->

## 13. Limitações e conclusão

O estudo está restrito a três bases monocromáticas, uma arquitetura própria de VAE, classificadores fixos e um conjunto discreto de condições experimentais. Não foi realizada avaliação humana sistemática da qualidade visual. Os intervalos de confiança não incorporam a variabilidade decorrente do treinamento de novos classificadores.

Os resultados indicam que a escolha da distribuição de amostragem influencia o desempenho generativo e que é possível reduzir a FCD sem retreinamento. A interação entre família e variância indica que não há uma configuração universalmente melhor entre as condições avaliadas.

A principal contribuição é a aplicação do planejamento experimental e da inferência estatística à investigação controlada do comportamento generativo do VAE, distinguindo evidência quantitativa de qualidade visual.

## 14. Referências

- KINGMA, D. P.; WELLING, M. *Auto-Encoding Variational Bayes*. ICLR, 2014. https://arxiv.org/abs/1312.6114
- PyTorch Examples. *Variational Autoencoder*. [Código público na revisão utilizada](https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/vae/main.py).
- Torchvision. *Datasets*. https://docs.pytorch.org/vision/stable/datasets.html
