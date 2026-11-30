"""Avalia os três modelos já ajustados no teste reservado, sem novos treinos.

Linhas das matrizes de confusão são as classes reais; colunas são previsões.
As probabilidades são escores dos modelos, não probabilidades clínicas validadas.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, roc_auc_score, roc_curve,
                             average_precision_score, precision_recall_curve)

from modelagem import ALVO, RAIZ, SEMENTE, avaliar
from preparacao_modelagem import PREDITORES, separar
from preprocessamento import preparar


CLASSES = ["Sem diabetes", "Pré-diabetes", "Diabetes"]
CORES = ["#64748b", "#0d9488", "#d97706"]


def grafico_comparacao(resumo, destino):
    x = np.arange(len(resumo))
    fig, eixos = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    for deslocamento, coluna, nome, cor in [(-0.2, "f1_macro_cv", "Validação cruzada", "#94a3b8"),
                                          (0.2, "f1_macro", "Teste reservado", "#0d9488")]:
        barras = eixos[0].bar(x + deslocamento, resumo[coluna], width=0.38, color=cor, label=nome)
        eixos[0].bar_label(barras, labels=[f"{v:.4f}" for v in resumo[coluna]], padding=4)
    eixos[0].set(title="F1 macro: validação cruzada e teste", ylabel="F1 macro")
    for i, (coluna, nome, cor) in enumerate(zip(
            ["precisao_macro", "recall_macro", "acuracia"],
            ["Precisão macro", "Sensibilidade macro", "Acurácia"], CORES)):
        eixos[1].bar(x + (i - 1) * 0.25, resumo[coluna], width=0.24, label=nome, color=cor)
    eixos[1].set(title="Métricas no teste", ylabel="Valor da métrica")
    for eixo in eixos:
        eixo.set(xticks=x, xticklabels=resumo.modelo, ylim=(0, 1))
        eixo.legend(fontsize=9)
        eixo.grid(axis="y", alpha=0.15)
        eixo.set_axisbelow(True)
        eixo.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Avaliação final | 86.468 registros de teste, sem balanceamento")
    fig.savefig(destino / "comparacao_teste.png", dpi=180)
    plt.close(fig)


def graficos_matrizes(matrizes, destino):
    fig, eixos = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for eixo, (nome, matriz) in zip(eixos, matrizes.items()):
        proporcoes = matriz / matriz.sum(axis=1, keepdims=True)
        mapa = eixo.imshow(proporcoes, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                valor = f"{matriz[i, j]:,}".replace(",", ".")
                eixo.text(j, i, f"{valor}\n{proporcoes[i, j]:.1%}", ha="center", va="center",
                          color="white" if proporcoes[i, j] > 0.5 else "black", fontsize=10)
        eixo.set(title=nome, xticks=range(3), yticks=range(3), xticklabels=CLASSES,
                 yticklabels=CLASSES, xlabel="Classe prevista", ylabel="Classe real")
        eixo.tick_params(axis="x", labelrotation=20)
    fig.colorbar(mapa, ax=eixos, label="Proporção dentro da classe real", shrink=0.8)
    fig.suptitle("Matrizes de confusão no teste | quantidade e percentual por linha")
    fig.savefig(destino / "matrizes_confusao.png", dpi=180)
    plt.close(fig)


def graficos_curvas(curvas, prevalencias, destino):
    for tipo, arquivo in [("roc", "curvas_roc.png"), ("pr", "curvas_precisao_sensibilidade.png")]:
        fig, eixos = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        for i, eixo in enumerate(eixos):
            for (nome, valores), cor in zip(curvas.items(), CORES):
                a, b, pontuacao = valores[i][tipo]
                eixo.plot(a, b, color=cor, label=f"{nome}: {pontuacao:.3f}",
                          drawstyle="steps-post" if tipo == "pr" else "default")
            if tipo == "roc":
                eixo.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1)
                eixo.set(xlabel="Taxa de falsos positivos", ylabel="Sensibilidade")
            else:
                eixo.axhline(prevalencias[i], linestyle="--", color="#94a3b8", linewidth=1)
                eixo.set(xlabel="Sensibilidade", ylabel="Precisão")
            eixo.set(title=CLASSES[i], xlim=(0, 1), ylim=(0, 1))
            eixo.legend(fontsize=8)
            eixo.grid(alpha=0.15)
        fig.suptitle("Curvas ROC por classe (um contra os demais) | legenda: AUROC" if tipo == "roc"
                     else "Precisão e sensibilidade por classe | legenda: AP; tracejado: prevalência")
        fig.savefig(destino / arquivo, dpi=180)
        plt.close(fig)


def main(raiz=RAIZ, saida=None):
    raiz = Path(raiz)
    destino = Path(saida or raiz) / "resultados/avaliacao_teste"
    destino.mkdir(parents=True, exist_ok=True)
    pasta_busca = raiz / "resultados/grid_search_ampliado"
    config_busca = json.loads((pasta_busca / "configuracao.json").read_text(encoding="utf-8"))
    modelos = json.loads((pasta_busca / "melhores_parametros.json").read_text(encoding="utf-8"))
    original = raiz / "data/Diabetes Health Indicators.csv"
    if hashlib.sha256(original.read_bytes()).hexdigest() != config_busca["sha256_fonte"]:
        raise ValueError("A base original difere da utilizada na busca de hiperparâmetros.")
    base = preparar(pd.read_csv(original))
    _, teste = separar(base)
    # Reconstrói o mesmo teste antes da imputação; o pipeline salvo aplica as regras.
    hash_teste = hashlib.sha256(np.asarray(teste.index, dtype="int64").tobytes()).hexdigest()
    registro_anterior = raiz / "resultados/avaliacao_teste/configuracao.json"
    if registro_anterior.exists():
        registrado = json.loads(registro_anterior.read_text(encoding="utf-8"))
        if hash_teste != registrado["sha256_indices_teste"]:
            raise ValueError("Os registros não correspondem ao teste reservado.")
    X, y = teste[PREDITORES], teste[ALVO]
    resumos, classes, matrizes, curvas, hashes_modelos = [], [], {}, {}, {}
    prevalencias = [float((y == i).mean()) for i in range(3)]
    for nome, registro in modelos.items():
        print(f"AVALIANDO | {nome} | {len(teste)} registros", flush=True)
        caminho = raiz / registro["arquivo_modelo"]
        hashes_modelos[nome] = hashlib.sha256(caminho.read_bytes()).hexdigest()
        modelo = joblib.load(caminho)
        if list(modelo.feature_names_in_) != PREDITORES or list(modelo.classes_) != [0, 1, 2]:
            raise ValueError(f"Esquema de entradas ou classes incorreto: {nome}")
        if modelo.named_steps["modelo"].get_params() != registro["parametros_modelo_salvo"]:
            raise ValueError(f"Os hiperparâmetros foram alterados: {nome}")
        inicio = perf_counter()
        previsto, probabilidades = modelo.predict(X), modelo.predict_proba(X)
        if not np.isfinite(probabilidades).all() or not np.allclose(probabilidades.sum(axis=1), 1):
            raise ValueError(f"Probabilidades inválidas: {nome}")
        metricas = avaliar(y, previsto)
        matriz = confusion_matrix(y, previsto, labels=[0, 1, 2])
        matrizes[nome], curvas[nome] = matriz, []
        aucs, aps = [], []
        for i, classe in enumerate(CLASSES):
            real_binario = (y == i).astype(int)
            auc = roc_auc_score(real_binario, probabilidades[:, i])
            ap = average_precision_score(real_binario, probabilidades[:, i])
            fpr, tpr, _ = roc_curve(real_binario, probabilidades[:, i])
            precisao, recall, _ = precision_recall_curve(real_binario, probabilidades[:, i], drop_intermediate=True)
            curvas[nome].append({"roc": (fpr, tpr, auc), "pr": (recall, precisao, ap)})
            tp = int(matriz[i, i]); fn = int(matriz[i].sum() - tp)
            fp = int(matriz[:, i].sum() - tp); tn = int(matriz.sum() - tp - fn - fp)
            chave = ["sem_diabetes", "pre_diabetes", "diabetes"][i]
            classes.append({"modelo": nome, "classe": classe, "suporte": int(matriz[i].sum()),
                            "precisao": metricas[f"precisao_{chave}"], "sensibilidade": metricas[f"recall_{chave}"],
                            "f1": metricas[f"f1_{chave}"], "especificidade": tn / (tn + fp),
                            "auroc_ovr": auc, "ap": ap, "vp": tp, "fn": fn, "fp": fp, "vn": tn})
            aucs.append(auc); aps.append(ap)
        arquivo = Path(registro["arquivo_modelo"]).stem.removesuffix("_selecionado")
        pd.DataFrame(matriz, index=CLASSES, columns=CLASSES).to_csv(destino / f"matriz_{arquivo}.csv", index_label="Classe real")
        resumos.append({"modelo": nome, "f1_macro_cv": registro["f1_macro_grade"], **metricas,
                        "f1_ponderado": f1_score(y, previsto, average="weighted"),
                        "auroc_ovr_macro": float(np.mean(aucs)), "ap_macro": float(np.mean(aps)),
                        "segundos_predicao_metricas": perf_counter() - inicio})
        pd.DataFrame(resumos).to_csv(destino / "metricas_modelos.csv", index=False)
        pd.DataFrame(classes).to_csv(destino / "metricas_por_classe.csv", index=False)
        print(f"RESULTADO | {nome} | F1 macro={metricas['f1_macro']:.4f} | acurácia={metricas['acuracia']:.4f}", flush=True)
    resumo = pd.DataFrame(resumos)
    grafico_comparacao(resumo, destino)
    graficos_matrizes(matrizes, destino)
    graficos_curvas(curvas, prevalencias, destino)
    configuracao = {"etapa": "Avaliação final de modelos fixos, sem treinamento ou seleção de hiperparâmetros",
                    "teste_avaliado": True, "registros_teste": len(teste), "semente": SEMENTE,
                    "classes_teste": y.value_counts().sort_index().to_dict(),
                    "sha256_fonte": config_busca["sha256_fonte"], "hashes_modelos": hashes_modelos,
                    "sha256_indices_teste": hashlib.sha256(np.asarray(teste.index, dtype="int64").tobytes()).hexdigest(),
                    "modelo_selecionado_cv": max(modelos, key=lambda n: modelos[n]["f1_macro_grade"]),
                    "maior_f1_macro_teste": resumo.loc[resumo.f1_macro.idxmax(), "modelo"]}
    (destino / "configuracao.json").write_text(json.dumps(configuracao, indent=2, ensure_ascii=False), encoding="utf-8")
    print("CONCLUÍDO: três modelos avaliados no teste reservado.", flush=True)
    return resumo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=RAIZ)
    parser.add_argument("--saida", type=Path)
    args = parser.parse_args()
    main(args.raiz, args.saida)
