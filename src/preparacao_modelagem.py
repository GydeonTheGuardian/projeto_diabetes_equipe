"""Prepara treino e teste sem usar o teste para estimar preenchimentos.

Para validação cruzada futura, crie um novo preparador em cada pipeline de
modelo e ajuste-o nos dados brutos de treino de cada fold.
"""


import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


MODA = ["_RFHYPE6", "GENHLTH", "_MICHD", "CVDSTRK3", "DIFFWALK",
        "EXERANY2", "SMOKE100", "HasHealthcare", "MEDCOST1"]
MEDIANA = ["BMI", "MENTHLTH", "PHYSHLTH"]
ORDINAIS = ["_AGEG5YR", "_EDUCAG"]
DESCONHECIDOS = ["_RFCHOL3", "_INCOMG1", "_CHOLCH3"]
PREDITORES = [*MODA, *MEDIANA, *ORDINAIS, *DESCONHECIDOS, "_SEX"]


def categoria_central_inferior(valores):
    """Estatística ajustada pelo SimpleImputer somente nas observações válidas."""
    return np.quantile(valores, 0.5, method="lower")


def criar_preparador():
    categorias = [
        [-1, 1, 2],
        [-1, 1, 2, 3, 4, 5, 6, 7],
        [-1, 1, 2, 3],
    ]
    return ColumnTransformer([
        ("moda", SimpleImputer(strategy="most_frequent"), MODA),
        ("mediana", SimpleImputer(strategy="median"), MEDIANA),
        ("ordinal", SimpleImputer(strategy=categoria_central_inferior), ORDINAIS),
        ("categorias", Pipeline([
            ("ausencia", SimpleImputer(strategy="constant", fill_value=-1)),
            ("codificacao", OneHotEncoder(
                categories=categorias, handle_unknown="error", sparse_output=False
            )),
        ]), DESCONHECIDOS),
        ("sexo", "passthrough", ["_SEX"]),
    ], verbose_feature_names_out=False)
