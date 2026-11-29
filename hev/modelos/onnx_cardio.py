"""Modelo pronto de cardiologia (saiyko/heart-disease-onnx), só executado, nunca treinado aqui."""
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import helper

from hev.dominio import variaveis as V


class ModeloOnnxCardio:
    """Regressão logística em ONNX com a mesma interface do scikit-learn (predict_proba, predict).

    Como é um modelo linear, o SHAP é exato: usa a média, a escala e os coeficientes gravados no próprio arquivo.
    """

    classes_ = np.array([0, 1])

    def __init__(self, caminho):
        self._sessao = ort.InferenceSession(str(caminho), providers=["CPUExecutionProvider"])
        att = {}
        for no in onnx.load(str(caminho)).graph.node:
            for a in no.attribute:
                att[(no.op_type, a.name)] = helper.get_attribute_value(a)
        self.offset = np.array(att[("Scaler", "offset")], dtype=float)
        self.escala = np.array(att[("Scaler", "scale")], dtype=float)
        self.coef = np.array(att[("LinearClassifier", "coefficients")], dtype=float)[len(V.FEATS):]
        self.intercepto = float(att[("LinearClassifier", "intercepts")][1])

    # ---------------------------------------------------------------- codificação
    @staticmethod
    def _codificar(A):
        X = np.array(A, dtype=float, copy=True)
        for f, mapa in V.ENC.items():
            j = V.FEATS.index(f)
            col = np.rint(X[:, j]).astype(int)
            out = np.full(len(col), np.nan)
            for k, v in mapa.items():
                out[col == k] = v
            falta = np.isnan(out)
            if falta.any():  # valor fora do dicionário: usa a categoria mais próxima
                out[falta] = [mapa[min(mapa, key=lambda k: abs(k - c))] for c in col[falta]]
            X[:, j] = out
        return X

    @staticmethod
    def _matriz(X):
        if isinstance(X, pd.DataFrame):
            return X[V.FEATS].values
        if isinstance(X, (list, tuple)) and X and isinstance(X[0], dict):
            return [[float(r[f]) for f in V.FEATS] for r in X]
        return np.asarray(X)

    # ---------------------------------------------------------------- previsão
    def probabilidade(self, X):
        """Probabilidade de doença (0 a 1). Aceita DataFrame, matriz ou lista de dicts."""
        Z = self._codificar(self._matriz(X)).astype(np.float32)
        return self._sessao.run(["probabilities"], {"input": Z})[0][:, 1]

    def predict_proba(self, X):
        p = self.probabilidade(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.probabilidade(X) >= 0.5).astype(int)

    def risco(self, v):
        """Risco em % de um paciente (dict com as 13 variáveis)."""
        return float(self.probabilidade([v])[0]) * 100

    def shap(self, v):
        """Contribuição exata (log-odds) de cada variável: coef × (valor codificado − média) × escala."""
        z = (self._codificar(self._matriz([v]))[0] - self.offset) * self.escala * self.coef
        return [{"f": f, "v": v[f], "c": float(z[j])} for j, f in enumerate(V.FEATS)]

    def valor_base(self):
        return 100 / (1 + np.exp(-self.intercepto))
