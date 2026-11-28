"""Limpa os 18 preditores do BRFSS e prepara o alvo de três classes.

As ausências aguardam preenchimento ajustado somente no treino.
"""

from pathlib import Path
import pandas as pd


RAIZ = Path(__file__).resolve().parent.parent
ORIGINAL = RAIZ / "data" / "Diabetes Health Indicators.csv"
TRATADA = RAIZ / "data" / "dados_tratados.csv"
# Respostas informativas por atributo, conforme o questionário.
DOMINIOS = {
    "_RFHYPE6": [1, 2], "_RFCHOL3": [1, 2], "GENHLTH": range(1, 6),
    "_MICHD": [1, 2], "CVDSTRK3": [1, 2], "DIFFWALK": [1, 2],
    "EXERANY2": [1, 2], "SMOKE100": [1, 2], "_SEX": [1, 2],
    "_AGEG5YR": range(1, 14), "_EDUCAG": range(1, 5),
    "_INCOMG1": range(1, 8), "MENTHLTH": [*range(1, 31), 88],
    "PHYSHLTH": [*range(1, 31), 88], "PRIMINS1": [*range(1, 11), 88],
    "MEDCOST1": [1, 2], "_CHOLCH3": [1, 2, 3],
}


def preparar(dados):
    # Só o alvo desconhecido elimina linhas. DIABETE4 permite auditoria.
    base = dados.loc[dados["DIABETE4"].isin([1, 2, 3, 4]),
                     ["DIABETE4", *DOMINIOS, "_BMI5"]].copy()
    for coluna, validos in DOMINIOS.items():
        base[coluna] = base[coluna].where(base[coluna].isin(validos))
    base[["MENTHLTH", "PHYSHLTH"]] = base[["MENTHLTH", "PHYSHLTH"]].replace(88, 0)
    base["BMI"] = base.pop("_BMI5") / 100
    base["HasHealthcare"] = base.pop("PRIMINS1").map(
        {**dict.fromkeys(range(1, 11), 1), 88: 0}
    )
    # Mantém o agrupamento definido para diabetes gestacional.
    base["Target_Diabetes"] = base["DIABETE4"].map({3: 0, 4: 1, 1: 2, 2: 2})
    return base


def main():
    original = pd.read_csv(ORIGINAL)
    tratada = preparar(original)
    temporario = TRATADA.with_suffix(".tmp")
    tratada.to_csv(temporario, index=False)
    temporario.replace(TRATADA)
    print(f"Entrada: {len(original)} registros. Saída: {len(tratada)}.")
    print(tratada["Target_Diabetes"].value_counts().sort_index())


if __name__ == "__main__":
    main()
