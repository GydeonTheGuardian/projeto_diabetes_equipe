"""Mostra o efeito do Random Oversampling no treino, sem duplicar CSVs."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from preparacao_modelagem import ALVO, RAIZ, SEMENTE, separar
from preprocessamento import preparar


def criar_balanceador():
    # Auto repete as classes menores até a quantidade da maior classe.
    return RandomOverSampler(random_state=SEMENTE)


def main(raiz=RAIZ):
    raiz = Path(raiz)
    treino, teste = separar(preparar(pd.read_csv(raiz / "data/Diabetes Health Indicators.csv")))
    antes = treino[ALVO].value_counts().sort_index()
    contagens = pd.DataFrame({"classe": antes.index, "treino_antes": antes.values,
                              "treino_depois": antes.max(),
                              "teste": teste[ALVO].value_counts().sort_index().values})
    destino = raiz / "resultados"
    destino.mkdir(exist_ok=True)
    contagens.to_csv(destino / "contagens_balanceamento.csv", index=False)
    # O resampling efetivo ocorre dentro dos pipelines, em cada fold de treino.
    eixo = contagens.set_index("classe")[["treino_antes", "treino_depois"]].plot.bar(
        figsize=(9, 5), color=["#94a3b8", "#17695b"], rot=0)
    eixo.set(xlabel="Classe: 0 = sem diabetes; 1 = pré-diabetes; 2 = diabetes",
             ylabel="Registros", title="Treino antes e depois do Random Oversampling")
    eixo.legend(["Antes", "Depois"])
    eixo.figure.tight_layout()
    eixo.figure.savefig(destino / "balanceamento_classes.png", dpi=180)
    plt.close(eixo.figure)
    print(contagens.to_string(index=False))
    return contagens


if __name__ == "__main__":
    main()
