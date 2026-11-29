"""Explicação local LIME: gráfico e texto saem de uma única execução."""
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from hev.dominio import variaveis as V
from hev.util.cache import CacheCalculo


@dataclass(frozen=True)
class ResultadoLime:
    png: str  # gráfico original da biblioteca LIME (exp.as_pyplot_figure), como data URI
    texto: str


class ServicoLime:
    """O LIME espera categorias codificadas de 0 a n-1; esta classe faz a ida e a volta.

    O cálculo e o gráfico são os da biblioteca LIME (as_pyplot_figure), só com os textos em português.
    """

    AMOSTRAS = 1500

    def __init__(self, registro, render):
        self._registro = registro
        self._render = render  # o mesmo renderizador do SHAP: a trava do pyplot precisa ser única
        self._cache = CacheCalculo()
        self._resultados = CacheCalculo(maximo=256)

    def _preparo(self):
        def criar():
            X = self._registro.base().X
            cat_idx = [i for i, f in enumerate(V.FEATS) if f in V.CAT]
            mapas = {V.FEATS[i]: {k: j for j, k in enumerate(sorted(X[V.FEATS[i]].unique()))} for i in cat_idx}
            nomes_cat = {i: [V.CAT[V.FEATS[i]].get(int(k), str(k)) for k in mapas[V.FEATS[i]]] for i in cat_idx}
            Xc = X[V.FEATS].copy()
            for f, mp in mapas.items():
                Xc[f] = Xc[f].map(mp)
            ex = LimeTabularExplainer(Xc.values, feature_names=[V.NOME[f] for f in V.FEATS], class_names=["Sem doença", "Com doença"],
                                      categorical_features=cat_idx, categorical_names=nomes_cat, mode="classification",
                                      discretize_continuous=True, random_state=self._registro.SEED)
            inversos = {f: {j: k for k, j in mp.items()} for f, mp in mapas.items()}
            return ex, mapas, inversos
        return self._cache.obter("preparo", criar)

    def explicar(self, m, cenario) -> ResultadoLime:
        m = self._registro.valida(m)
        return self._resultados.obter((m, cenario), lambda: self._explicar(m, cenario))

    def _explicar(self, m, cenario):
        v = dict(cenario)
        ex, mapas, inversos = self._preparo()
        x = np.array([mapas[f].get(v[f], v[f]) if f in mapas else v[f] for f in V.FEATS], dtype=float)
        modelo = self._registro.modelo(m)

        def prever(A):
            df = pd.DataFrame(np.asarray(A), columns=V.FEATS)
            for f, mp in inversos.items():
                df[f] = df[f].round().clip(0, len(mp) - 1).astype(int).map(mp)
            return modelo.predict_proba(df[V.FEATS])

        exp = ex.explain_instance(x, prever, num_features=10, num_samples=self.AMOSTRAS, labels=(1,))
        regras = exp.as_list(label=1)
        with self._render.trava:
            fig = exp.as_pyplot_figure(label=1)
            fig.set_size_inches(8.6, 4.6)
            ax = fig.axes[0]
            ax.set_title("LIME · Explicação Local para: Com Doença")
            ax.set_xlabel("← reduz o risco (vermelho)        aumenta o risco (verde) →")
            png = self._render.png(fig)
        return ResultadoLime(png, self._texto(regras[:5]))

    @staticmethod
    def _texto(regras):
        positivas = [r for r, peso in regras if peso > 0]
        negativas = [r for r, peso in regras if peso < 0]
        texto = ""
        if positivas:
            texto += "As condições que mais empurraram o risco para cima foram " + ", ".join(positivas[:3]) + ". "
        if negativas:
            texto += "As condições que mais empurraram o risco para baixo foram " + ", ".join(negativas[:3]) + ". "
        return texto + "Estas são regras locais aproximadas para este cenário."
