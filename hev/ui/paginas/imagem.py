"""Exames de imagem: uma radiografia com Grad-CAM (assistencial) e todas as radiografias (gestão)."""
from dash import dcc, html

from hev.dominio.formatacao import Formatador as fmt
from hev.ui.paginas.base import Pagina


class PaginaImagem(Pagina):

    def _confusao(self, fonte):
        imagens = self.s.repo.imagens()
        rotulos = ["Sem achados", "Tuberculose"]
        return [{"real": real, "previsto": prev,
                 "n": sum(1 for x in imagens if x["fonte"].startswith(fonte) and int(x["target"]) == i and (x["p_tb"] >= 0.5) == bool(j))}
                for i, real in enumerate(rotulos) for j, prev in enumerate(rotulos)]

    def render(self, iid=None):
        c, repo, F = self.c, self.s.repo, self.s.figuras
        r = repo.imagem(iid)
        roc = repo.tabela("tb_roc")
        fontes = list(dict.fromkeys(x["model"] for x in roc))
        curvas = [(f.split(" (")[0], [x for x in roc if x["model"] == f], repo.metrica("tb_metrics", f, "AUC-ROC")) for f in fontes]
        rotulos = ("Sem achados", "Tuberculose")
        return [
            c.card(html.Div([html.Span("Radiografia", className="eyebrow"),
                             dcc.Dropdown(id="iid", options=[{"label": f"{x['iid']} · {repo.fonte_curta(x)} · {x['label'].lower()}", "value": x["iid"]} for x in repo.imagens()],
                                          value=r["iid"], clearable=False, style={"minWidth": "320px"}),
                             html.Span(id="tb-desc", className="muted sm")], className="hrow")),
            c.card(html.Div(id="tb-dx", className="dx")),
            html.Div([
                c.card(html.Div([html.Div([html.P("Explicação Visual · Radiografia de Tórax", className="eyebrow"), html.H3(["Onde o Modelo Olhou ", c.info("gradcam")])]),
                                 c.seg("imode", [("over", "Sobreposição"), ("side", "Lado a lado"), ("orig", "Original")], "over")], className="card-h"),
                       html.P(id="tb-hint", className="hint"), html.Div(id="tb-vis"),
                       html.Div([html.Span("baixa relevância"), html.I(), html.Span("alta relevância")], className="scale")),
                c.card(html.Div(id="tb-side")),
            ], className="g2"),
            html.Div([html.H2("Desempenho do Modelo por Fonte"),
                      html.Span(f"AUC {fmt.nf(repo.metrica('tb_metrics', 'Reportado no card (ensemble)', 'AUC-ROC'), 3)} informada pelo autor (ensemble de 3 redes) · aqui uma rede, 30 imagens por fonte",
                                className="muted sm")], className="sec-h"),
            html.Div([
                c.card(html.H3(["Curva ROC ", c.info("roc")]), dcc.Graph(figure=F.roc(curvas), config=F.CFG, className="sq")),
                c.card(html.H3(["Matriz de Confusão · Rahman ", c.info("matriz")]), c.matriz_confusao(self._confusao("Rahman"), rotulos)),
                c.card(html.H3("Matriz de Confusão · Montgomery"), c.matriz_confusao(self._confusao("Montgomery"), rotulos)),
                c.card(html.H3(["Métricas: Card do Autor × Fontes ", c.info("metricas")]), c.tabela_metricas(repo.tabela("tb_metrics"))),
            ], className="g2"),
        ]


class PaginaImagemGestao(Pagina):

    def render(self):
        c, F = self.c, self.s.figuras
        return [
            html.Div([html.Div([html.P("Exames de Imagem · Tuberculose", className="eyebrow"), html.H2("Todas as Radiografias", className="big-h")]),
                      html.Span("60 radiografias · 2 fontes · modelo pronto JRLR22/rt26", className="muted sm")], className="sec-h"),
            html.Div(id="tbands", className="bands"),
            c.card(html.Div(id="tab-rx", className="tbl-w")),
            c.card(html.H3(["Probabilidade por Fonte e Rótulo ", c.info("strip")]), dcc.Graph(id="strip", figure=F.faixa_rx(), config=F.CFG)),
        ]
