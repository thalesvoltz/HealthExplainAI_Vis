"""Metadados: origem dos dados e modelos, e dicionário de variáveis."""
from dash import html

from hev.dominio import variaveis as V
from hev.ui.paginas.base import Pagina


class PaginaMetadados(Pagina):

    def render(self, area="cardio"):
        return self._cardio() if area == "cardio" else self._imagem()

    def _cardio(self):
        c, a = self.c, self.c.link
        dicionario = html.Table([
            html.Thead(html.Tr([html.Th(x) for x in ["Coluna", "Nome", "Descrição", "Valores"]])),
            html.Tbody(
                [html.Tr([html.Td(html.Code(f)), html.Td(V.NOME[f]), html.Td(V.DESC[f]),
                          html.Td(", ".join(V.CAT[f].values()) if f in V.CAT else f"{V.RANGE[f][0]} a {V.RANGE[f][1]}{V.UN.get(f, '')}", className="sm")])
                 for f in V.FEATS]
                + [html.Tr([html.Td(html.Code("target")), html.Td("Desfecho"), html.Td("Doença coronariana confirmada na angiografia (estenose > 50%)."),
                            html.Td("0 sem doença, 1 com doença", className="sm")])]),
        ])
        return [
            c.card(html.H3("Doença Coronariana"), c.descricao([
                ("Base", a("xaitalk/heart-disease-cleveland", "https://huggingface.co/datasets/xaitalk/heart-disease-cleveland")),
                ("Origem", [a("UCI Heart Disease (Cleveland)", "https://archive.ics.uci.edu/dataset/45/heart+disease"), ", CC BY 4.0"]),
                ("Registros", "303, dos quais 297 sem valores ausentes"),
                ("Desfecho", "Estenose > 50% em artéria coronária na angiografia"),
            ])),
            c.card(html.H3("Dicionário de Variáveis"), html.Div(dicionario, className="tbl-w")),
        ]

    def _imagem(self):
        c, a = self.c, self.c.link
        return [
            c.card(html.H3("Tuberculose"), c.descricao([
                ("Fonte de treino", [a("Tuberculosis (TB) Chest X-ray Database", "https://doi.org/10.1109/ACCESS.2020.3031384"), " (fonte do modelo)"]),
                ("Fonte 1", [a("realsudarshan/chest-xray-tb-pneumonia", "https://huggingface.co/datasets/realsudarshan/chest-xray-tb-pneumonia"), " (base Rahman), 30 imagens"]),
                ("Fonte 2", [a("Famatsu123/Montgomery", "https://huggingface.co/datasets/Famatsu123/Montgomery"), " (base Montgomery, com laudo), 30 imagens"]),
                ("Modelo", [a("JRLR22/rt26-models", "https://huggingface.co/JRLR22/rt26-models"), ", DenseNet121 normal × tuberculose"]),
                ("Explicação", "Grad-CAM na última camada convolucional"),
                ("Desempenho", "AUC 0,985 informada pelo autor (ensemble). Resultado medido por fonte neste painel"),
            ])),
        ]
