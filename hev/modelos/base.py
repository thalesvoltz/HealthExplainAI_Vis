"""Classe base dos modelos de classificação da doença coronariana."""
import copy
import hashlib
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from hev.dominio import variaveis as V


class ModeloClassificacao(ABC):
    """Interface comum: treinar, prever probabilidade e criar o próprio explicador SHAP.

    Para incluir um modelo novo, crie uma subclasse num arquivo próprio e adicione-a em `RegistroModelos.CLASSES`.
    """

    chave: str = ""
    nome: str = ""
    treinavel: bool = True        # False: modelo pronto, nunca treinado aqui
    mostra_arvore: bool = False   # True: a tela oferece a árvore de decisão em vez de SHAP/LIME
    SEED = 42

    def __init__(self):
        self.estimador = None
        self.prob_validacao = None  # probabilidades por validação cruzada (avaliação honesta)
        self.dobras = None          # dobra (0 a 4) em que cada paciente da base ficou no teste
        self.estimadores_cv = None  # os 5 modelos da validação cruzada: o k-ésimo não viu os pacientes da dobra k

    # ---------------------------------------------------------------- treino
    @abstractmethod
    def _novo_estimador(self):
        """Estimador do scikit-learn (ou compatível) ainda não treinado."""

    def _ajustar_para_previsao(self):
        """Gancho chamado depois do treino (e depois de carregar do disco) para deixar a previsão rápida."""

    def treinar(self, X, y):
        """Validação cruzada de 5 dobras (guarda os 5 modelos) e o modelo final com a base toda.

        Os modelos das dobras são usados para os pacientes da própria base: cada paciente é sempre previsto e explicado
        pelo modelo que não o viu no treino, em todas as telas. O modelo final fica para pacientes novos.
        """
        y = np.asarray(y)
        cv = StratifiedKFold(5, shuffle=True, random_state=self.SEED)
        self.dobras = np.empty(len(y), dtype=int)
        self.prob_validacao = np.empty(len(y))
        self.estimadores_cv = []
        for k, (treino, teste) in enumerate(cv.split(X, y)):
            est = self._novo_estimador().fit(X.iloc[treino], y[treino])
            self.prob_validacao[teste] = est.predict_proba(X.iloc[teste][V.FEATS])[:, 1]
            self.dobras[teste] = k
            self.estimadores_cv.append(est)
        self.estimador = self._novo_estimador().fit(X, y)
        self._ajustar_para_previsao()
        return self

    def da_dobra(self, k):
        """Cópia deste modelo usando o estimador da dobra k (o que não viu os pacientes dessa dobra)."""
        if self.estimadores_cv is None:
            return self
        novo = copy.copy(self)
        novo.estimador = self.estimadores_cv[k]
        novo._ajustar_para_previsao()
        return novo

    def assinatura(self, X, y):
        """Muda quando mudam os dados, os hiperparâmetros ou a versão da biblioteca: invalida o cache em disco."""
        h = hashlib.sha1()
        h.update(type(self).__name__.encode())
        h.update(repr(sorted(self._novo_estimador().get_params().items())).encode())
        h.update(self.versao_biblioteca().encode())
        h.update(np.ascontiguousarray(X.values).tobytes())
        h.update(np.ascontiguousarray(y).tobytes())
        return h.hexdigest()[:12]

    @staticmethod
    def versao_biblioteca():
        import sklearn
        return sklearn.__version__

    def estado(self):
        return {"estimador": self.estimador, "prob_validacao": self.prob_validacao, "dobras": self.dobras, "estimadores_cv": self.estimadores_cv}

    def restaurar(self, estado):
        self.estimador = estado["estimador"]
        self.prob_validacao = estado["prob_validacao"]
        self.dobras = estado["dobras"]  # KeyError em arquivos antigos: o registro treina de novo
        self.estimadores_cv = estado["estimadores_cv"]
        self._ajustar_para_previsao()
        return self

    # ---------------------------------------------------------------- previsão
    def predict_proba(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.asarray(X), columns=V.FEATS)
        return self.estimador.predict_proba(X[V.FEATS])

    def probabilidade(self, X):
        return self.predict_proba(X)[:, 1]

    # ---------------------------------------------------------------- explicação
    @abstractmethod
    def explicador_shap(self, fundo):
        """Explicador SHAP adequado a este tipo de modelo; `fundo` é a amostra de referência."""
