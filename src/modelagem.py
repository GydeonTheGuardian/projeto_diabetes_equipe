"""Busca final: 55 configurações, Stratified 10-fold e seleção por F1 macro.

Execução: python src/modelagem.py --tarefas 4
O teste de 20% fica reservado para avaliacao.py. O pipeline ajusta a imputação
e o Random Oversampling exclusivamente nos dados de treino de cada fold.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from balanceamento import criar_balanceador
from preparacao_modelagem import ALVO, RAIZ, SEMENTE, PREDITORES, criar_preparador, separar
from preprocessamento import preparar


CLASSES = ["sem_diabetes", "pre_diabetes", "diabetes"]
ARQUIVOS = {"Decision Tree": "decision_tree", "Random Forest": "random_forest", "AdaBoost": "adaboost"}
GRADES = {
    "Decision Tree": {"modelo__max_depth": [2, 3, 4, 5, 6, None],
                      "modelo__criterion": ["gini", "entropy"], "modelo__min_samples_leaf": [1, 5, 10]},
    "Random Forest": [
        {"modelo__n_estimators": [50, 100, 500], "modelo__criterion": ["gini", "entropy"],
         "modelo__max_features": ["sqrt", "log2"], "modelo__max_depth": [16],
         "modelo__min_samples_leaf": [10]},
        {"modelo__n_estimators": [100], "modelo__criterion": ["gini"],
         "modelo__max_features": ["sqrt"], "modelo__max_depth": [None], "modelo__min_samples_leaf": [1]}],
    "AdaBoost": {"modelo__n_estimators": [50, 100], "modelo__learning_rate": [0.01, 0.1, 1.0]},
}


def criar_modelos():
    # Mantém os padrões da biblioteca, exceto semente e limite de threads.
    return {"Decision Tree": DecisionTreeClassifier(random_state=SEMENTE),
            "Random Forest": RandomForestClassifier(random_state=SEMENTE, n_jobs=min(8, os.cpu_count() or 1)),
            "AdaBoost": AdaBoostClassifier(random_state=SEMENTE)}


def criar_pipeline(modelo):
    return Pipeline([("preparacao", criar_preparador()),
                     ("balanceamento", criar_balanceador()), ("modelo", modelo)])


def avaliar(real, previsto):
    precisao, recall, f1, _ = precision_recall_fscore_support(real, previsto, labels=[0, 1, 2], zero_division=0)
    resultado = {"f1_macro": f1.mean(), "precisao_macro": precisao.mean(),
                 "recall_macro": recall.mean(), "acuracia": accuracy_score(real, previsto)}
    for i, classe in enumerate(CLASSES):
        resultado.update({f"precisao_{classe}": precisao[i], f"recall_{classe}": recall[i], f"f1_{classe}": f1[i]})
    return resultado


def pontuar(pipeline, X, y):
    return avaliar(y, pipeline.predict(X))


def gravar_json(conteudo, destino):
    destino.write_text(json.dumps(conteudo, indent=2, ensure_ascii=False), encoding="utf-8")


def main(raiz=RAIZ, saida=None, tarefas=4):
    if tarefas < 1:
        raise ValueError("Use pelo menos uma tarefa paralela.")
    raiz, saida = Path(raiz), Path(saida or raiz)
    destino, pesos = saida / "resultados/grid_search_ampliado", saida / "modelos"
    destino.mkdir(parents=True, exist_ok=True)
    pesos.mkdir(parents=True, exist_ok=True)
    original = raiz / "data/Diabetes Health Indicators.csv"
    treino, teste = separar(preparar(pd.read_csv(original)))
    X, y = treino[PREDITORES], treino[ALVO]
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEMENTE)
    config = {"sha256_fonte": hashlib.sha256(original.read_bytes()).hexdigest(),
              "semente": SEMENTE, "n_splits": 10, "metrica_principal": "f1_macro", "grades": GRADES,
              "combinacoes": sum(len(ParameterGrid(g)) for g in GRADES.values()),
              "avaliacoes_cv": 550, "registros_treino": len(treino), "registros_teste_reservados": len(teste),
              "procedimento": "Imputação e Random Oversampling dentro do pipeline de cada fold",
              "teste_avaliado": False, "concluido": False}
    gravar_json(config, destino / "configuracao.json")
    melhores, comparacoes, rodadas = {}, [], []
    for nome, modelo in criar_modelos().items():
        paralelismo = min(2, tarefas) if nome == "Random Forest" else tarefas
        busca = GridSearchCV(criar_pipeline(modelo), GRADES[nome], scoring=pontuar, cv=cv,
                             refit="f1_macro", n_jobs=paralelismo, pre_dispatch=paralelismo,
                             error_score="raise", verbose=2)
        inicio = perf_counter()
        busca.fit(X, y)
        resultados = pd.DataFrame(busca.cv_results_)
        resultados.to_csv(destino / f"grade_{ARQUIVOS[nome]}.csv", index=False)
        # Cada grade contém também os padrões da biblioteca: comparação sem outra busca.
        padrao = modelo.get_params()
        indice_padrao = next(i for i, p in enumerate(resultados.params)
                            if all(padrao[k.removeprefix("modelo__")] == v for k, v in p.items()))
        indice = busca.best_index_
        metricas = [c.removeprefix("mean_test_") for c in resultados if c.startswith("mean_test_")]
        linha = {"modelo": nome, "segundos_busca": perf_counter() - inicio}
        for metrica in metricas:
            valores = [resultados.loc[indice, f"split{i}_test_{metrica}"] for i in range(10)]
            linha.update({f"{metrica}_inicial": float(resultados.loc[indice_padrao, f"mean_test_{metrica}"]),
                          f"{metrica}_grid": float(np.mean(valores)),
                          f"{metrica}_grid_desvio": float(np.std(valores, ddof=1))})
        for i in range(10):
            rodadas.append({"modelo": nome, "rodada": i + 1,
                            **{m: resultados.loc[indice, f"split{i}_test_{m}"] for m in metricas}})
        arquivo = f"modelos/{ARQUIVOS[nome]}_selecionado.joblib"
        joblib.dump(busca.best_estimator_, saida / arquivo, compress=3)
        melhores[nome] = {"melhores_parametros_grade": {k.removeprefix("modelo__"): v for k, v in busca.best_params_.items()},
                          "f1_macro_grade": linha["f1_macro_grid"], "f1_macro_inicial": linha["f1_macro_inicial"],
                          "origem_selecionada": "Grid Search",
                          "parametros_modelo_salvo": busca.best_estimator_.named_steps["modelo"].get_params(),
                          "arquivo_modelo": arquivo}
        comparacoes.append(linha)
        pd.DataFrame(comparacoes).to_csv(destino / "comparacao_inicial_grid.csv", index=False)
        pd.DataFrame(rodadas).to_csv(destino / "metricas_selecionados_por_rodada.csv", index=False)
        gravar_json(melhores, destino / "melhores_parametros.json")
        print(f"{nome}: F1 macro CV = {linha['f1_macro_grid']:.4f}", flush=True)
    comparacao = pd.DataFrame(comparacoes)
    eixo = comparacao.set_index("modelo")[["f1_macro_inicial", "f1_macro_grid"]].plot.bar(
        figsize=(10, 5), ylim=(0, 1), rot=0, color=["#94a3b8", "#17695b"])
    eixo.set(ylabel="F1 macro", title="Padrão da biblioteca e melhor configuração | 10-fold")
    eixo.legend(["Padrão", "Grid Search"])
    eixo.figure.tight_layout()
    eixo.figure.savefig(destino / "comparacao_grid_search.png", dpi=180)
    plt.close(eixo.figure)
    config["concluido"] = True
    gravar_json(config, destino / "configuracao.json")
    return comparacao


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=RAIZ)
    parser.add_argument("--saida", type=Path)
    parser.add_argument("--tarefas", type=int, default=4)
    args = parser.parse_args()
    main(args.raiz, args.saida, args.tarefas)
