# Classificação de diabetes com Python

Projeto da disciplina **Tópicos em Big Data em Python**. Comparamos **Decision Tree, Random Forest e AdaBoost** para classificar registros em **sem diabetes, pré-diabetes e diabetes**, usando dados do BRFSS 2023.

- **[Abrir o simulador público](https://gydeontheguardian.github.io/projeto_diabetes_equipe/)**
- [Acesso alternativo ao simulador](https://simulador-diabetes-equipe.stonyring19.chatgpt.site/)
- [Guia de estudo para a apresentação](docs/guia_apresentacao.txt)
- [Slides completos em PDF](docs/apresentacao_projeto.pdf)
- [Tabela da análise exploratória](docs/analise_exploratoria.csv)
- [Métricas finais](resultados/avaliacao_teste/metricas_modelos.csv) e [resultados por classe](resultados/avaliacao_teste/metricas_por_classe.csv)

O simulador é uma demonstração acadêmica. **A classificação não confirma nem descarta diabetes.** A base é dos Estados Unidos e o desempenho em usuários brasileiros não foi validado.

## O que foi feito e por quê

1. **Base original preservada.** O arquivo de entrada contém 433.323 registros e 20 colunas. Trata-se do recorte utilizado pelo projeto, e não de todas as variáveis do questionário BRFSS.
2. **Seleção de 18 atributos.** Indicadores de saúde, hábitos, características demográficas e acesso à saúde representam diferentes aspectos do problema. `DIABTYPE` ficou fora das entradas porque revela diretamente o tipo de diabetes. A seleção foi conceitual, sem seleção automática por importância.
3. **Análise exploratória.** Identificamos vazios e códigos de desconhecimento ou recusa. Um código pode ser válido em uma coluna e representar ausência em outra. A tabela completa está em `docs/analise_exploratoria.csv`.
4. **Tratamento do alvo.** Removemos 984 registros sem alvo conhecido. `Target_Diabetes` recebe 0 para sem diabetes, 1 para pré-diabetes e 2 para diabetes. O agrupamento adotado inclui 3.253 respostas de diabetes gestacional na classe diabetes; essa decisão limita a interpretação como condição atual.
5. **Tratamento dos preditores.** Usamos moda em nove atributos categóricos, mediana para IMC e dias de saúde ruim, categoria central inferior para idade e escolaridade, e categoria de ausência para colesterol alto, renda e exame de colesterol. Sexo estava completo e válido.
6. **Transformações.** `_BMI5 / 100` produz `BMI`; o código 88 de saúde mental e física vira zero dias; `PRIMINS1` produz `HasHealthcare`. One-Hot Encoding em três atributos representa ausência e categorias sem ordenar artificialmente essas entradas. Os 18 preditores resultam em **30 entradas numéricas**.
7. **Base tratada.** Mantivemos 432.339 registros sem valores ausentes, com 30 entradas numéricas, `DIABETE4` para auditoria e `Target_Diabetes` como alvo: **32 colunas no CSV**. Não aplicamos exclusão por outliers nem remoção automática de linhas com respostas idênticas.
8. **Divisão e balanceamento.** A separação estratificada 80/20, com semente 42, reservou 345.871 registros para treino e 86.468 para teste. O Random Oversampling aumenta cada classe do treino completo para 286.965 exemplos, totalizando 860.895. São repetições, não novas pessoas.
9. **Otimização.** Grid Search avaliou 55 combinações com **Stratified K-Fold de 10 divisões** e F1 macro como critério. Preparação e oversampling ficam dentro do pipeline de cada fold de treino. As validações e o teste mantêm a distribuição original.
10. **Avaliação e simulador.** Avaliamos os três modelos finais no mesmo teste reservado. O Random Forest foi selecionado pelo maior F1 macro de validação. O simulador usa esses modelos já treinados, exportados para execução no navegador.

## Atributos e tratamento de ausências

| Atributos | Tratamento |
|---|---|
| `_RFHYPE6`, `GENHLTH`, `_MICHD`, `CVDSTRK3`, `DIFFWALK`, `EXERANY2`, `SMOKE100`, `HasHealthcare`, `MEDCOST1` | Moda |
| `BMI`, `MENTHLTH`, `PHYSHLTH` | Mediana |
| `_AGEG5YR`, `_EDUCAG` | Categoria central inferior |
| `_RFCHOL3`, `_INCOMG1`, `_CHOLCH3` | Categoria de ausência (-1) e One-Hot Encoding |
| `_SEX` | Mantido, sem ausências na base |

Os preenchimentos da exportação do CSV foram ajustados no treino da divisão fixa e aplicados à base inteira. Para modelagem, os scripts partem da original: cada fold ajusta sua própria preparação. Não use o CSV já preenchido como substituto desse procedimento na validação cruzada.

## Distribuição das classes

| Classe | Base tratada | Treino antes do ROS | Treino depois do ROS | Teste sem ROS |
|---|---:|---:|---:|---:|
| Sem diabetes | 358.706 | 286.965 | 286.965 | 71.741 |
| Pré-diabetes | 10.594 | 8.475 | 286.965 | 2.119 |
| Diabetes | 63.039 | 50.431 | 286.965 | 12.608 |
| **Total** | **432.339** | **345.871** | **860.895** | **86.468** |

## Melhores configurações

| Modelo | Configuração selecionada |
|---|---|
| Decision Tree | `criterion='gini'`, `max_depth=4`, `min_samples_leaf=1` |
| Random Forest | `n_estimators=500`, `criterion='entropy'`, `max_depth=16`, `min_samples_leaf=10`, `max_features='sqrt'` |
| AdaBoost | `n_estimators=50`, `learning_rate=0.1`, estimador fraco padrão |

Todos usam `random_state=42`. Os demais hiperparâmetros seguem os padrões da biblioteca, com limitação de paralelismo na floresta. Na melhor Decision Tree, `min_samples_leaf` 1, 5 e 10 empataram; a busca selecionou a primeira configuração. A grade completa e os resultados das 550 avaliações de CV estão em `resultados/grid_search_ampliado/`.

## Resultados finais

| Modelo | F1 macro CV | F1 macro teste | Acurácia teste | Precisão em pré-diabetes | Sensibilidade em pré-diabetes |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 0,4124 | 0,4065 | 60,11% | 3,39% | 28,93% |
| **Random Forest** | **0,4298** | **0,4292** | **67,32%** | **4,10%** | **11,99%** |
| AdaBoost | 0,4206 | 0,4175 | 65,55% | 3,99% | 21,66% |

O Random Forest apresentou o maior F1 macro, mas **nenhum dos modelos identificou bem a classe pré-diabetes**. No teste, ele acertou 254 dos 2.119 casos dessa classe. A acurácia isolada não é suficiente para avaliar uma base desbalanceada.

As três matrizes de confusão estão em `resultados/avaliacao_teste/`: linhas representam classes reais e colunas representam previsões, na ordem sem diabetes, pré-diabetes e diabetes. O arquivo `matrizes_confusao.png` mostra quantidades e percentuais por linha. Também preservamos curvas ROC e precisão-sensibilidade.

## Como acessar e executar

### Somente demonstrar

Abra o [simulador público](https://gydeontheguardian.github.io/projeto_diabetes_equipe/). O professor não precisa baixar o projeto, instalar Python ou entrar em uma conta. O primeiro uso baixa os arquivos dos modelos e pode levar alguns segundos, dependendo da conexão.

### Executar o simulador localmente

Na pasta do projeto, com Python instalado:

```sh
python iniciar_simulador.py
```

O navegador abre `http://127.0.0.1:8501`. Encerre com Ctrl+C. O simulador já exportado usa apenas o servidor da biblioteca padrão; não precisa instalar os pacotes de treinamento para essa demonstração.

### Reproduzir a análise em Python

Os modelos `.joblib` usam **Git LFS**. Para obter uma cópia completa:

```sh
git lfs install
git clone https://github.com/GydeonTheGuardian/projeto_diabetes_equipe.git
cd projeto_diabetes_equipe
git lfs pull
python -m pip install -r requirements.txt
```

O projeto foi verificado com Python 3.12.14 e as dependências fixadas. Para avaliar os modelos existentes, sem repetir o treinamento:

```sh
python src/avaliacao.py
```

Para reproduzir todas as etapas, na ordem:

```sh
python src/preprocessamento.py
python src/balanceamento.py
python src/modelagem.py --tarefas 4
python src/avaliacao.py
python src/exportar_simulador.py
python iniciar_simulador.py
```

`modelagem.py` refaz a busca de 55 configurações e os ajustes finais; é a etapa demorada. Os modelos e resultados já estão disponíveis. Se refizer a busca, os arquivos de resultados e modelos serão substituídos. `--tarefas 1` reduz o paralelismo.

## Simulador

O formulário faz 19 perguntas para representar 18 atributos, pois peso e altura produzem o IMC. O Random Forest apresenta a primeira classificação; o botão **Ver outros modelos** mostra Decision Tree e AdaBoost com as mesmas respostas.

As categorias e a preparação correspondem ao projeto atual. Respostas não informadas seguem as regras do pipeline. A renda mensal em reais reaproveita a adaptação aproximada por faixas do simulador anterior, baseada na PNAD 2023. Essa adaptação não constitui conversão cambial ou validação para o Brasil.

As respostas são processadas localmente no navegador e não são enviadas nem salvas. A interface foi testada em celular e computador. Conferimos **86.498 perfis**, incluindo os 86.468 registros do teste e 30 casos adicionais, totalizando **259.494 classificações sem divergência** em relação aos modelos Python.

## Organização

```text
data/                       Base original e base tratada
src/                        Preparação, balanceamento, busca, avaliação e exportação
modelos/                    Três pipelines finais (.joblib via Git LFS)
resultados/                 Contagens, grades, métricas, matrizes e gráficos
simulador/                  Interface e modelos exportados para o navegador
docs/                       Guia de estudo e tabela exploratória
.github/workflows/          Publicação automática do simulador no GitHub Pages
iniciar_simulador.py         Servidor local do simulador
```

## Fontes e limitações

- [CDC: BRFSS 2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html)
- [Dicionário das variáveis calculadas](https://www.cdc.gov/brfss/annual_data/2023/pdf/2023-calculated-variables-version4-508.pdf)
- [PNAD Contínua: microdados da primeira visita](https://ftp.ibge.gov.br/Trabalho_e_Rendimento/Pesquisa_Nacional_por_Amostra_de_Domicilios_continua/Anual/Microdados/Visita/Visita_1/)

O alvo é autorrelatado, o agrupamento inclui diabetes gestacional e a base contém padrões de respostas repetidos. A divisão é aleatória por registro, sem identificação de pessoas para agrupamento. Não avaliamos generalização externa, calibração clínica ou desempenho no Brasil. Essas limitações e as decisões de preparação estão explicadas no guia de estudo.
