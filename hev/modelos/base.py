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
    As variáveis usadas, o número de dobras da validação cruzada e os hiperparâmetros vêm da página Calibragem do Modelo.
    """

    chave: str = ""
    nome: str = ""
    mostra_arvore: bool = False   # True: a tela oferece a árvore de decisão em vez de SHAP/LIME
    HIPER: tuple = ()             # hiperparâmetros ajustáveis na calibragem (configuracao.Hiper)
    SEED = 42

    def __init__(self, variaveis=None, hiper=None, dobras=5):
        self.variaveis = list(variaveis or V.FEATS)
        self.hiper = {h.param: h.valida((hiper or {}).get(h.param, h.padrao)) for h in self.HIPER}
        self.n_dobras = int(dobras)
        self.treinavel = True       # False: modelo pronto, nunca treinado aqui
        self.estimador = None
        self.prob_validacao = None  # probabilidades por validação cruzada (avaliação honesta)
        self.dobras = None          # dobra (0 a k-1) em que cada paciente da base ficou no teste
        self.estimadores_cv = None  # os k modelos da validação cruzada: o k-ésimo não viu os pacientes da dobra k

    @classmethod
    def hiper_padrao(cls):
        return {h.param: h.padrao for h in cls.HIPER}

    # ---------------------------------------------------------------- treino
    @abstractmethod
    def _novo_estimador(self):
        """Estimador do scikit-learn (ou compatível) ainda não treinado, com os hiperparâmetros de `self.hiper`."""

    def _ajustar_para_previsao(self):
        """Gancho chamado depois do treino (e depois de carregar do disco) para deixar a previsão rápida."""

    def treinar(self, X, y):
        """Validação cruzada de k dobras (guarda os k modelos) e o modelo final com a base toda.

        Os modelos das dobras são usados para os pacientes da própria base: cada paciente é sempre previsto e explicado
        pelo modelo que não o viu no treino, em todas as telas. O modelo final fica para pacientes novos.
        """
        X, y = X[self.variaveis], np.asarray(y)
        cv = StratifiedKFold(self.n_dobras, shuffle=True, random_state=self.SEED)
        self.dobras = np.empty(len(y), dtype=int)
        self.prob_validacao = np.empty(len(y))
        self.estimadores_cv = []
        for k, (treino, teste) in enumerate(cv.split(X, y)):
            est = self._novo_estimador().fit(X.iloc[treino], y[treino])
            self.prob_validacao[teste] = est.predict_proba(X.iloc[teste])[:, 1]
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
        """Muda quando mudam os dados, as variáveis, as dobras, os hiperparâmetros ou a biblioteca: invalida o cache em disco."""
        h = hashlib.sha1()
        h.update(type(self).__name__.encode())
        h.update(repr(sorted(self._novo_estimador().get_params().items())).encode())
        h.update(repr((self.variaveis, self.n_dobras)).encode())
        h.update(self.versao_biblioteca().encode())
        h.update(np.ascontiguousarray(X[self.variaveis].values).tobytes())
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
    def tabela(self, X):
        """DataFrame só com as variáveis deste modelo. Aceita DataFrame (com ao menos essas colunas) ou matriz
        com as colunas deste modelo ou com as 13 do dicionário."""
        if isinstance(X, pd.DataFrame):
            return X[self.variaveis]
        A = np.asarray(X, dtype=float)
        colunas = self.variaveis if A.shape[1] == len(self.variaveis) else V.FEATS
        return pd.DataFrame(A, columns=colunas)[self.variaveis]

    def predict_proba(self, X):
        return self.estimador.predict_proba(self.tabela(X))

    def probabilidade(self, X):
        return self.predict_proba(X)[:, 1]

    # ---------------------------------------------------------------- explicação
    @abstractmethod
    def explicador_shap(self, fundo):
        """Explicador SHAP adequado a este tipo de modelo; `fundo` é a amostra de referência (só as variáveis do modelo)."""
