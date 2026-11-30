"""Dados clínicos: calibragem do modelo (faixas de risco usadas no painel)."""
from dash import html

from hev.dominio.formatacao import FaixaRisco
from hev.ui.paginas.base import Pagina


class PaginaCalibragem(Pagina):

    def render(self):
        return [
            self.c.card(html.H3("Faixas de Risco Atuais"), html.P(FaixaRisco.descricao(), className="explanation")),
        ]
