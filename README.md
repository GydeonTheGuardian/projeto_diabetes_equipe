# Diabetes — preparação dos dados

Novo projeto da disciplina Tópicos em Big Data em Python. O objetivo é classificar registros em sem diabetes, pré-diabetes e diabetes. Esta entrega reúne o tratamento inicial e as regras de preparação para os colegas continuarem o trabalho.

## Arquivos

- `data/Diabetes Health Indicators.csv` é a base original, preservada com 433.323 registros e 20 colunas.
- `data/dados_tratados.csv` contém 432.339 registros, 18 preditores, o alvo original `DIABETE4` para auditoria e o alvo de modelagem `Target_Diabetes`.
- `src/preprocessamento.py` reproduz a limpeza a partir da original.
- `src/preparacao_modelagem.py` fornece `PREDITORES` e `criar_preparador()` para integrar o tratamento ao pipeline de cada modelo.

## O que foi feito e por quê

1. Selecionamos 18 atributos de saúde, hábitos, características demográficas e acesso à saúde. Excluímos `DIABTYPE` das entradas porque informa diretamente o tipo de diabetes.
2. Removemos 984 registros com alvo desconhecido, recusado ou vazio. Mantivemos os demais registros mesmo quando há ausência em preditores, para reduzir a perda de informação.
3. Substituímos códigos de desconhecimento e recusa por vazio, respeitando o significado de cada coluna. Em saúde mental e física, 88 virou zero dias.
4. Convertemos `_BMI5` para `BMI` dividindo por 100. Os valores extremos foram preservados para análise da equipe.
5. Transformamos `PRIMINS1` em `HasHealthcare`, com 1 para cobertura, 0 para ausência de cobertura e vazio para informação desconhecida.
6. Criamos o alvo com 0 para sem diabetes (358.706 registros), 1 para pré-diabetes (10.594) e 2 para diabetes (63.039). Os 3.253 casos de diabetes gestacional estão agrupados em diabetes, conforme a decisão adotada até aqui.
7. Definimos imputação pela moda para respostas categóricas, mediana para IMC e dias de saúde ruim, e categoria central inferior para faixa etária e escolaridade. Se os dois códigos centrais forem diferentes, usamos o menor para manter uma categoria válida.
8. Colesterol alto, faixa de renda e realização do exame recebem uma categoria própria de ausência e One-Hot Encoding. Isso representa os 18 preditores em 30 colunas numéricas.

**A base tratada ainda contém ausências.** Os valores para preenchimento devem ser aprendidos somente no treino, inclusive dentro de cada fold da validação cruzada. Isso evita usar informações do teste na preparação. A divisão estratificada 80/20 com semente 42 foi experimentada, mas os arquivos divididos foram retirados desta entrega para que a equipe conduza as próximas decisões.

## Como continuar

Use Python 3.12 e execute, na raiz do projeto:

```sh
python -m pip install -r requirements.txt
python src/preprocessamento.py
```

Para modelagem, separe `X = dados[PREDITORES]` e `y = dados["Target_Diabetes"]`. Coloque `criar_preparador()` antes do classificador em um pipeline. Ajuste o pipeline no treino e use-o para transformar ou prever os dados de teste.

A equipe ainda definirá a estratégia de balanceamento e a configuração dos experimentos. As cópias balanceadas, os resultados temporários e as etapas intermediárias foram retirados. A técnica de balanceamento deve ser aplicada somente ao treino de cada fold.

## Fontes e limites

- [CDC — dados e documentação BRFSS 2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html)
- [Dicionário das variáveis calculadas](https://www.cdc.gov/brfss/annual_data/2023/pdf/2023-calculated-variables-version4-508.pdf)

Os dados são de uma pesquisa dos Estados Unidos. O agrupamento de diabetes gestacional, a imputação de ausências e a adaptação para outras populações precisam ser discutidos nos resultados. O projeto tem finalidade acadêmica.
