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
    png: str   # bar plot da biblioteca LIME (exp.as_pyplot_figure), como data URI
    html: str  # explanation plot da biblioteca LIME (exp.as_html): página com probabilidades, regras e valores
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

    def _preparo(self, fs):
        """Explicador LIME para uma lista de variáveis (as do modelo, definidas na calibragem)."""
        def criar():
            X = self._registro.base().X
            cat_idx = [i for i, f in enumerate(fs) if f in V.CAT]
            mapas = {fs[i]: {k: j for j, k in enumerate(sorted(X[fs[i]].unique()))} for i in cat_idx}
            nomes_cat = {i: [V.CAT[fs[i]].get(int(k), str(k)) for k in mapas[fs[i]]] for i in cat_idx}
            Xc = X[fs].copy()
            for f, mp in mapas.items():
                Xc[f] = Xc[f].map(mp)
            ex = LimeTabularExplainer(Xc.values, feature_names=[V.NOME[f] for f in fs], class_names=["Sem doença", "Com doença"],
                                      categorical_features=cat_idx, categorical_names=nomes_cat, mode="classification",
                                      discretize_continuous=True, random_state=self._registro.SEED)
            inversos = {f: {j: k for k, j in mp.items()} for f, mp in mapas.items()}
            return ex, mapas, inversos
        return self._cache.obter(("preparo", tuple(fs)), criar)

    def explicar(self, m, cenario) -> ResultadoLime:
        m = self._registro.valida(m)
        return self._resultados.obter((self._registro.versao, m, cenario), lambda: self._explicar(m, cenario))

    def _explicar(self, m, cenario):
        v = dict(cenario)
        modelo = self._registro.modelo(m)
        fs = list(modelo.variaveis)
        ex, mapas, inversos = self._preparo(fs)
        x = np.array([mapas[f].get(v[f], v[f]) if f in mapas else v[f] for f in fs], dtype=float)

        def prever(A):
            df = pd.DataFrame(np.asarray(A), columns=fs)
            for f, mp in inversos.items():
                df[f] = df[f].round().clip(0, len(mp) - 1).astype(int).map(mp)
            return modelo.predict_proba(df)

        exp = ex.explain_instance(x, prever, num_features=min(10, len(fs)), num_samples=self.AMOSTRAS, labels=(1,))
        regras = exp.as_list(label=1)
        with self._render.trava:
            fig = exp.as_pyplot_figure(label=1)
            fig.set_size_inches(8.6, 4.6)
            ax = fig.axes[0]
            ax.set_title("LIME · Explicação Local para: Com Doença")
            ax.set_xlabel("← reduz o risco (vermelho)        aumenta o risco (verde) →")
            png = self._render.png(fig)
        return ResultadoLime(png, self._html(exp), self._texto(regras[:5]))

    # Textos fixos do HTML da biblioteca (lime/bundle.js) e o valor "True" da tabela (a regra vale para o paciente)
    TRADUCOES_HTML = [("'Prediction probabilities'", "'Probabilidades previstas'"),
                      ("text('Feature')", "text('Variável')"), ("text('Value')", "text('Valor')")]
    # Larguras: a biblioteca fixa as regras em 350 px e corta com "..." os nomes maiores que metade disso;
    # aqui as regras (centro) ganham espaço e a tabela de valores (direita) fica mais estreita, com letra menor e sem
    # as barras de rolagem que a biblioteca força (overflow: scroll) mesmo quando a tabela cabe inteira.
    # !important porque o CSS da biblioteca é inserido depois, pelo JavaScript dela.
    ESTILO_HTML = ("<style>body{margin:0;font-family:'Plus Jakarta Sans','Segoe UI',sans-serif;color:#141C26}"
                   ".lime,.lime text,.lime td{font-family:'Plus Jakarta Sans','Segoe UI',sans-serif!important}"
                   ".lime.predict_proba{width:235px!important}.lime.explanation{width:520px!important}"
                   ".lime.table_div{flex:1 0 225px!important;overflow:visible!important;max-height:none!important}.lime.table_div td{font-size:11px!important;padding:1px 4px!important}</style>")

    def _html(self, exp):
        """Visualização completa da biblioteca LIME (exp.as_html): probabilidades, regras e valores do paciente."""
        h = exp.as_html(labels=(1,))
        for de, para in self.TRADUCOES_HTML:
            h = h.replace(de, para)
        inicio = h.rfind("exp.show_raw_tabular(")  # só na tabela de valores, para não mexer no código da biblioteca
        if inicio >= 0:
            h = h[:inicio] + h[inicio:].replace('"True"', '"Sim"')
        return h.replace("</head>", self.ESTILO_HTML + "</head>", 1)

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
