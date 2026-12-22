"""Metadados: origem dos dados e modelos, e dicionário de variáveis."""
from dash import html

from hev.dominio import variaveis as V
from hev.dominio.formatacao import FUNDAMENTO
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
            self._faixas("cardio", "Faixas de Risco (Sinaleira)"),
        ]

    def _imagem(self):
        c, a = self.c, self.c.link
        return [
            c.card(html.H3("Câncer de Mama"), c.descricao([
                ("Base", [a("BreastMNIST (MedMNIST v2)", "https://medmnist.com/"), ", Yang et al., Scientific Data, 2023, CC BY 4.0"]),
                ("Origem", [a("Breast Ultrasound Images Dataset", "https://doi.org/10.1016/j.dib.2019.104863"), ", Al-Dhabyani et al., Data in Brief, 2020"]),
                ("Registros", "780 ultrassonografias na divisão oficial: 546 de treino, 78 de validação e 156 de teste"),
                ("Classes", "Maligno × benigno ou normal"),
                ("Modelo", [a("sdoerrich97/colorist_densenet121_breastmnist", "https://huggingface.co/sdoerrich97/colorist_densenet121_breastmnist_s71397589"),
                            ", DenseNet121 pronta (Doerrich et al., 2026, licença MIT), sem treino aqui"]),
                ("Explicações", "Grad-CAM (pytorch-grad-cam), SHAP (Partition com desfoque, shap.image_plot) e LIME (superpixels SLIC), todos com as figuras das próprias bibliotecas"),
                ("Desempenho", "Medido nas 156 imagens de teste, que o modelo não viu no treino"),
            ])),
            self._faixas("mama", "Faixas de Suspeita (Sinaleira)"),
        ]

    def _faixas(self, area, titulo):
        """Como os limites verde, amarelo e vermelho foram definidos, com a literatura que os fundamenta."""
        c, f = self.c, FUNDAMENTO[area]
        cor = {"Verde": "b-baixo", "Amarelo": "b-mod", "Vermelho": "b-alto"}
        tabela = html.Table([
            html.Thead(html.Tr([html.Th(x) for x in ["Sinaleira", "Probabilidade do modelo", f["coluna"]]])),
            html.Tbody([html.Tr([html.Td(html.Span([html.I(), s], className=f"chip {cor[s]}")), html.Td(faixa), html.Td(cat, className="sm")])
                        for s, faixa, cat in f["tabela"]]),
        ])
        refs = {r["ref"]: r for r in self.s.repo.tabela("references")}
        fontes = html.Ul([html.Li([html.B(refs[k]["titulo"]), ". ", refs[k]["autoria"], ". ",
                                   c.link(refs[k]["url"], refs[k]["url"]) if refs[k].get("url") else None])
                          for k in f["refs"] if k in refs], className="sm")
        return c.card(html.H3(titulo), html.Div(tabela, className="tbl-w"),
                      *[html.P(t, className="explanation just") for t in f["texto"]],
                      html.P(html.B("Referências"), className="explanation"), fontes)
