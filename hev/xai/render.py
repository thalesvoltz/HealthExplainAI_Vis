"""Conversão de figuras do matplotlib em PNG (data URI) para mostrar no navegador."""
import base64
import io
import re
import threading

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class RenderizadorPng:
    """O pyplot não é seguro entre threads: todo desenho deve acontecer dentro de `with render.trava:`."""

    TRADUCOES = {"higher": "aumenta", "lower": "reduz", "base value": "valor base", "High": "Alto", "Low": "Baixo",
                 "Feature value": "Valor da variável", "SHAP value": "Valor SHAP (efeito na probabilidade de doença)"}
    # textos com número: "Sum of 4 other features" (bar plot) e "4 other features" (waterfall)
    TRADUCOES_RE = [(re.compile(r"^Sum of (\d+) other features$"), r"Soma das outras \1 variáveis"),
                    (re.compile(r"^(\d+) other features$"), r"Outras \1 variáveis")]

    def __init__(self, dpi=110):
        self.trava = threading.Lock()
        self._dpi = dpi
        plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": "#C9D1DC", "figure.facecolor": "white"})

    def _traduzir(self, fig):
        textos = list(fig.texts)
        for ax in fig.axes:
            textos += ax.texts + [ax.xaxis.label, ax.yaxis.label] + list(ax.get_yticklabels())
        for t in textos:
            if t.get_text() != self._traduz(t.get_text()):
                t.set_text(self._traduz(t.get_text()))
        # Os rótulos do eixo y são redesenhados a partir da lista do eixo (mudar o texto não basta): troca a lista
        # e devolve a cor e o tamanho de cada rótulo, que a biblioteca SHAP define um a um.
        for ax in fig.axes:
            for menor in (False, True):
                rotulos = ax.get_yticklabels(minor=menor)
                novos = [self._traduz(t.get_text()) for t in rotulos]
                if novos != [t.get_text() for t in rotulos]:
                    estilo = [(t.get_color(), t.get_fontsize()) for t in rotulos]
                    ax.set_yticks(ax.get_yticks(minor=menor), labels=novos, minor=menor)
                    for t, (cor, tamanho) in zip(ax.get_yticklabels(minor=menor), estilo):
                        t.set_color(cor)
                        t.set_fontsize(tamanho)

    def _traduz(self, texto):
        if texto in self.TRADUCOES:
            return self.TRADUCOES[texto]
        for padrao, troca in self.TRADUCOES_RE:
            if padrao.match(texto):
                return padrao.sub(troca, texto)
        return texto

    def png(self, fig=None):
        """Fecha a figura e devolve 'data:image/png;base64,...'. Sem argumento, usa a figura atual do pyplot."""
        fig = fig or plt.gcf()
        self._traduzir(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=self._dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
