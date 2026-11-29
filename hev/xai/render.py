"""Conversão de figuras do matplotlib em PNG (data URI) para mostrar no navegador."""
import base64
import io
import threading

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class RenderizadorPng:
    """O pyplot não é seguro entre threads: todo desenho deve acontecer dentro de `with render.trava:`."""

    TRADUCOES = {"higher": "aumenta", "lower": "reduz", "base value": "valor base", "High": "Alto", "Low": "Baixo",
                 "Feature value": "Valor da variável"}

    def __init__(self, dpi=110):
        self.trava = threading.Lock()
        self._dpi = dpi
        plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": "#C9D1DC", "figure.facecolor": "white"})

    def _traduzir(self, fig):
        textos = list(fig.texts)
        for ax in fig.axes:
            textos += ax.texts + [ax.xaxis.label, ax.yaxis.label] + list(ax.get_yticklabels())
        for t in textos:
            if t.get_text() in self.TRADUCOES:
                t.set_text(self.TRADUCOES[t.get_text()])

    def png(self, fig=None):
        """Fecha a figura e devolve 'data:image/png;base64,...'. Sem argumento, usa a figura atual do pyplot."""
        fig = fig or plt.gcf()
        self._traduzir(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=self._dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
