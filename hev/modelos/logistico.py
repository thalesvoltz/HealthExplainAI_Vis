"""Regressão logística: o modelo pronto do Hugging Face (ONNX), nunca treinado aqui."""
import numpy as np
import pandas as pd
import shap

from hev.dominio import variaveis as V
from hev.modelos.base import ModeloClassificacao


class ModeloLogistico(ModeloClassificacao):

    chave = "lr"
    nome = "Regressão Logística"
    treinavel = False

    def __init__(self, modelo_onnx):
        super().__init__()
        self.estimador = modelo_onnx

    def _novo_estimador(self):
        return self.estimador

    def treinar(self, X, y):
        self.prob_validacao = self.estimador.probabilidade(X)  # avaliado na base toda: não foi treinado aqui
        return self

    def predict_proba(self, X):
        return self.estimador.predict_proba(X)

    def explicador_shap(self, fundo):
        f = lambda A: self.estimador.probabilidade(pd.DataFrame(np.asarray(A), columns=V.FEATS))
        return shap.PermutationExplainer(f, shap.maskers.Independent(fundo, max_samples=20), seed=self.SEED)
