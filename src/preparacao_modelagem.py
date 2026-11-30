"""Prepara treino e teste sem usar o teste para estimar preenchimentos.

Para validação cruzada futura, crie um novo preparador em cada pipeline de
modelo e ajuste-o nos dados brutos de treino de cada fold.
"""


import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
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
RAIZ = Path(__file__).resolve().parent.parent
ALVO = "Target_Diabetes"
SEMENTE = 42


def separar(base):
    """Reproduz a divisão fixa de 80% para treino e 20% para teste."""
    return train_test_split(base, test_size=0.20, stratify=base[ALVO],
                            random_state=SEMENTE)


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
