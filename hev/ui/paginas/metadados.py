"""Metadados: origem dos dados e modelos, dicionário de variáveis, importação de CSV e referências."""
from dash import dcc, html

from hev.dominio import variaveis as V
from hev.ui.paginas.base import Pagina


class PaginaMetadados(Pagina):

    def render(self, area="cardio"):
        return self._cardio() if area == "cardio" else self._imagem()

    def _referencias(self, ids):
        c = self.c
        linhas = [r for r in self.s.repo.tabela("references") if r["ref"] in ids]
        tabela = html.Table([
            html.Thead(html.Tr([html.Th(x) for x in ["Ref.", "Tipo", "Título", "Autoria", "Uso"]])),
            html.Tbody([html.Tr([html.Td(r["ref"]), html.Td(r["tipo"]),
                                 html.Td(c.link(r["titulo"], r["url"]) if r.get("url") else r["titulo"]),
                                 html.Td(r["autoria"], className="sm"), html.Td(r["uso"], className="sm")]) for r in linhas]),
        ])
        return c.card(html.H3("Referências"), html.Div(tabela, className="tbl-w"))

    @staticmethod
    def _cabecalho(area, subtitulo):
        return html.Div([html.Div([html.P(area, className="eyebrow"), html.H2("Metadados", className="big-h")]),
                         html.Span(subtitulo, className="muted sm")], className="sec-h")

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
            self._cabecalho("Dados clínicos", "Origem dos dados e dos modelos clínicos"),
            c.card(html.H3("Doença Coronariana"), c.descricao([
                ("Base", a("xaitalk/heart-disease-cleveland", "https://huggingface.co/datasets/xaitalk/heart-disease-cleveland")),
                ("Origem", [a("UCI Heart Disease (Cleveland)", "https://archive.ics.uci.edu/dataset/45/heart+disease"), ", CC BY 4.0"]),
                ("Registros", "303, dos quais 297 sem valores ausentes"),
                ("Desfecho", "Estenose > 50% em artéria coronária na angiografia"),
                ("Classificação", [a("saiyko/heart-disease-onnx", "https://huggingface.co/saiyko/heart-disease-onnx"), " (Regressão Logística, ONNX). Random Forest e XGBoost treinados aqui"]),
                ("Avaliação", "Validação cruzada de 5 partes para os modelos treinados aqui"),
                ("Explicação", "Bibliotecas SHAP (summary, force e dependence plot) e LIME (explanation plot)"),
            ])),
            c.card(html.H3("Dicionário de Variáveis"), html.Div(dicionario, className="tbl-w")),
            c.card(html.H3("Importar Dados Novos"),
                   html.P("CSV com as 13 colunas da base (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal), nos códigos da UCI. Cada linha é avaliada ao vivo pelo modelo.", className="muted sm"),
                   dcc.Upload(html.Div(["Arraste um CSV aqui ou ", html.B("clique para escolher")]), id="upload", className="upload", accept=".csv"),
                   html.Div(id="imp-out")),
            self._referencias({"D1", "D2", "M1", "X1", "X2", "P1"}),
        ]

    def _imagem(self):
        c, a = self.c, self.c.link
        return [
            self._cabecalho("Exames de imagem", "Origem das radiografias e do modelo de análise"),
            c.card(html.H3("Tuberculose"), c.descricao([
                ("Fonte de treino", [a("Tuberculosis (TB) Chest X-ray Database", "https://doi.org/10.1109/ACCESS.2020.3031384"), " (fonte do modelo)"]),
                ("Fonte 1", [a("realsudarshan/chest-xray-tb-pneumonia", "https://huggingface.co/datasets/realsudarshan/chest-xray-tb-pneumonia"), " (base Rahman), 30 imagens"]),
                ("Fonte 2", [a("Famatsu123/Montgomery", "https://huggingface.co/datasets/Famatsu123/Montgomery"), " (base Montgomery, com laudo), 30 imagens"]),
                ("Modelo", [a("JRLR22/rt26-models", "https://huggingface.co/JRLR22/rt26-models"), ", DenseNet121 normal × tuberculose"]),
                ("Explicação", "Grad-CAM na última camada convolucional"),
                ("Desempenho", "AUC 0,985 informada pelo autor (ensemble). Resultado medido por fonte neste painel"),
            ])),
            self._referencias({"M2", "D3", "D4", "D5", "X3"}),
        ]
