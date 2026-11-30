"""Exporta os modelos finais para o navegador, sem treinar ou alterar pesos.

Execute na raiz do projeto: python src/exportar_simulador.py
As árvores usam tabelas binárias compactadas, mantendo limiares e valores em
float64. O navegador não recebe registros nem índices das pessoas do treino.
"""

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from preparacao_modelagem import RAIZ, PREDITORES, MODA, MEDIANA, ORDINAIS, DESCONHECIDOS


def gravar_arvores(arvores, caminho):
    """Compartilha valores repetidos sem arredondar os dados das árvores."""
    tamanhos = [a.tree_.node_count for a in arvores]
    raizes = np.r_[0, np.cumsum(tamanhos)[:-1]].astype("<u4")
    features = np.concatenate([a.tree_.feature for a in arvores])
    limites = np.concatenate([a.tree_.threshold for a in arvores])
    folhas = features < 0
    valores = np.concatenate([a.tree_.value[:, 0, :] for a in arvores])[folhas]
    # sklearn armazena proporções nas folhas; normaliza como predict_proba().
    valores = valores / valores.sum(axis=1, keepdims=True)
    probabilidades, ids_folhas = np.unique(valores, axis=0, return_inverse=True)
    limiares, ids_limiares = np.unique(limites[~folhas], return_inverse=True)
    if len(limiares) > 65535:
        raise ValueError("Quantidade de limiares excede o formato binário.")
    referencias = np.zeros(len(features), dtype="<u4")
    for arvore, raiz in zip(arvores, raizes):
        t = arvore.tree_
        internos = t.children_left >= 0
        # Nas árvores salvas, o filho esquerdo é sempre o próximo nó.
        if not np.array_equal(t.children_left[internos], np.flatnonzero(internos) + 1):
            raise ValueError("Ordem de nós incompatível com o exportador.")
        posicoes = int(raiz) + np.flatnonzero(internos)
        referencias[posicoes] = int(raiz) + t.children_right[internos]
    referencias[folhas] = ids_folhas
    indices_limites = np.zeros(len(features), dtype="<u2")
    indices_limites[~folhas] = ids_limiares
    features = np.where(folhas, 255, features).astype("u1")
    dados = bytearray(struct.pack("<4I", len(raizes), len(features), len(limiares), len(probabilidades)))
    for vetor in [raizes, features, indices_limites, referencias,
                  limiares.astype("<f8"), probabilidades.astype("<f8").ravel()]:
        dados.extend(b"\0" * (-len(dados) % 8))
        dados.extend(vetor.tobytes())
    caminho.write_bytes(gzip.compress(bytes(dados), compresslevel=9, mtime=0))
    return {"arquivo": "modelos/" + caminho.name,
            "sha256": hashlib.sha256(caminho.read_bytes()).hexdigest(),
            "bytes": caminho.stat().st_size}


def preparacao(preparador):
    valores = {}
    for grupo, colunas in [("moda", MODA), ("mediana", MEDIANA), ("ordinal", ORDINAIS)]:
        valores.update(zip(colunas, preparador.named_transformers_[grupo].statistics_.tolist()))
    codificador = preparador.named_transformers_["categorias"].named_steps["codificacao"]
    return {"preditores": PREDITORES, "preenchimentos": valores,
            "categorias": dict(zip(DESCONHECIDOS, [c.tolist() for c in codificador.categories_])),
            "ordem_numericas": [*MODA, *MEDIANA, *ORDINAIS], "sexo": "_SEX",
            "entradas_transformadas": preparador.get_feature_names_out().tolist()}


def main(raiz=RAIZ, saida=None):
    raiz = Path(raiz)
    destino = Path(saida or raiz / "simulador")
    (destino / "modelos").mkdir(parents=True, exist_ok=True)
    parametros = json.loads((raiz / "resultados/grid_search_ampliado/melhores_parametros.json").read_text(encoding="utf-8"))
    metricas = pd.read_csv(raiz / "resultados/avaliacao_teste/metricas_modelos.csv").set_index("modelo")
    manifesto = {"formato": 1, "classes": ["Sem diabetes", "Pré-diabetes", "Diabetes"],
                 "principal": "random_forest", "modelos": [], "preparacao": None,
                 "fonte_codigos": "https://www.cdc.gov/brfss/annual_data/2023/pdf/2023-calculated-variables-version4-508.pdf"}
    for nome, registro in parametros.items():
        arquivo = raiz / registro["arquivo_modelo"]
        pipeline = joblib.load(arquivo)
        esquema = preparacao(pipeline.named_steps["preparacao"])
        if manifesto["preparacao"] not in (None, esquema):
            raise ValueError("Os modelos não compartilham as regras de preparação.")
        manifesto["preparacao"] = esquema
        modelo = pipeline.named_steps["modelo"]
        arvores = list(getattr(modelo, "estimators_", [modelo]))
        chave = arquivo.stem.removesuffix("_selecionado")
        partes = []
        for inicio in range(0, len(arvores), 25):
            caminho = destino / "modelos" / f"{chave}_{inicio // 25:02}.bin.gz"
            partes.append(gravar_arvores(arvores[inicio:inicio + 25], caminho))
        manifesto["modelos"].append({"chave": chave, "nome": nome,
            "tipo": "adaboost" if chave == "adaboost" else "arvores",
            "arvores": len(arvores), "partes": partes,
            "pesos": modelo.estimator_weights_[:len(arvores)].tolist() if chave == "adaboost" else [],
            "sha256_joblib": hashlib.sha256(arquivo.read_bytes()).hexdigest(),
            "f1_macro_cv": registro["f1_macro_grade"], "f1_macro_teste": float(metricas.loc[nome, "f1_macro"]),
            "hiperparametros": registro["melhores_parametros_grade"]})
        print(f"Exportado: {nome}, {len(arvores)} árvores, {sum(p['bytes'] for p in partes) / 1e6:.2f} MB", flush=True)
    (destino / "manifesto.json").write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifesto


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=RAIZ)
    parser.add_argument("--saida", type=Path)
    args = parser.parse_args()
    main(args.raiz, args.saida)
