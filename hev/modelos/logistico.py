"""Regressão logística.

Com a configuração padrão (as 13 variáveis e os hiperparâmetros do autor), é o modelo pronto do Hugging Face (ONNX),
nunca treinado aqui. Se a calibragem mudar as variáveis ou os hiperparâmetros, passa a ser treinada aqui com a
mesma receita do autor (padronização + regressão logística), agora com validação cruzada.
"""
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hev.dominio import variaveis as V
from hev.modelos.base import ModeloClassificacao
from hev.modelos.configuracao import Hiper

# Categorias sem ordem (o código 4 não é "mais" que o 2): entram como colunas sim/não em vez de número.
NOMINAIS = ("cp", "restecg", "slope", "thal")


class ModeloLogistico(ModeloClassificacao):

    chave = "lr"
    nome = "Regressão Logística"
    HIPER = (
        Hiper("C", "Regularização (C)", 1.0,
              "Controla o quanto o modelo pode confiar em cada variável. Valores baixos encolhem os pesos: o modelo fica mais simples e cauteloso. "
              "Valores altos deixam o modelo seguir mais de perto os pacientes do treino, com risco de decorá-los (overfitting).",
              opcoes=((0.01, "0,01"), (0.1, "0,1"), (1.0, "1"), (10.0, "10"), (100.0, "100"))),
        Hiper("penalty", "Tipo de Regularização", "l2",
              "L2 diminui um pouco o peso de todas as variáveis. L1 pode zerar o peso das menos úteis, e o modelo passa a usar menos variáveis.",
              opcoes=(("l2", "L2 (Ridge)"), ("l1", "L1 (Lasso)"))),
    )

    def __init__(self, modelo_onnx, variaveis=None, hiper=None, dobras=5):
        super().__init__(variaveis, hiper, dobras)
        self._onnx = modelo_onnx
        # O modelo publicado só vale com a configuração dele: as 13 variáveis e os hiperparâmetros padrão.
        self.publicado = self.variaveis == V.FEATS and self.hiper == self.hiper_padrao()
        self.treinavel = not self.publicado
        if self.publicado:
            self.estimador = modelo_onnx

    def _novo_estimador(self):
        if self.publicado:
            return self._onnx
        nominais = [f for f in self.variaveis if f in NOMINAIS]
        outras = [f for f in self.variaveis if f not in NOMINAIS]
        preparo = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), nominais), ("num", StandardScaler(), outras)])
        # l1_ratio 1 = L1 e 0 = L2 (o parâmetro penalty ficou obsoleto no scikit-learn 1.8)
        lr = LogisticRegression(C=self.hiper["C"], l1_ratio=1 if self.hiper["penalty"] == "l1" else 0, solver="liblinear",
                                max_iter=2000, random_state=self.SEED)
        return Pipeline([("preparo", preparo), ("lr", lr)])

    def _ajustar_para_previsao(self):
        """Copia os números do pipeline treinado (categorias, média, escala, pesos) para prever com numpy.

        O pipeline do scikit-learn leva alguns milissegundos por chamada, e o SHAP por permutação chama o modelo
        milhares de vezes: com a conta direta, o SHAP da base cai de ~50 s para poucos segundos. O resultado é o mesmo.
        """
        if self.publicado:
            return
        preparo, lr = self.estimador.named_steps["preparo"], self.estimador.named_steps["lr"]
        nominais = [f for f in self.variaveis if f in NOMINAIS]
        outras = [f for f in self.variaveis if f not in NOMINAIS]
        self._cat = ([(self.variaveis.index(f), np.asarray(c, dtype=float)) for f, c in zip(nominais, preparo.named_transformers_["cat"].categories_)]
                     if nominais else [])
        self._num = [self.variaveis.index(f) for f in outras]
        escala = preparo.named_transformers_["num"] if outras else None
        self._media = escala.mean_ if outras else np.zeros(0)
        self._escala = escala.scale_ if outras else np.ones(0)
        self._coef, self._intercepto = lr.coef_[0], float(lr.intercept_[0])

    def _rapido(self, X):
        A = self.tabela(X).to_numpy(dtype=float)
        colunas = [(A[:, [j]] == cats[None, :]).astype(float) for j, cats in self._cat]  # sim/não por categoria (desconhecida: tudo 0)
        colunas.append((A[:, self._num] - self._media) / self._escala)
        p = 1 / (1 + np.exp(-(np.hstack(colunas) @ self._coef + self._intercepto)))
        return np.column_stack([1 - p, p])

    def treinar(self, X, y):
        if not self.publicado:
            return super().treinar(X, y)
        self.prob_validacao = self.estimador.probabilidade(X)  # avaliado na base toda: não foi treinado aqui
        return self

    def assinatura(self, X, y):
        return super().assinatura(X, y) if not self.publicado else "publicado"

    def predict_proba(self, X):
        if self.publicado:
            return self.estimador.predict_proba(self.tabela(X))
        return self._rapido(X)

    def explicador_shap(self, fundo):
        f = lambda A: self.probabilidade(pd.DataFrame(A, columns=self.variaveis))
        return shap.PermutationExplainer(f, shap.maskers.Independent(fundo, max_samples=20), seed=self.SEED)
