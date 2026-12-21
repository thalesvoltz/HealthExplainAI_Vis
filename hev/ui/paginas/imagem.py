"""Exames de imagem (câncer de mama em ultrassonografia): uma imagem com Grad-CAM, SHAP ou LIME (assistencial) e todas as imagens de teste (gestão)."""
from dash import dcc, html

from hev.ui.paginas.base import Pagina

METODOS_RX = [("gradcam", "Grad-CAM"), ("shap", "SHAP"), ("lime", "LIME")]


class PaginaImagem(Pagina):
    """Visão assistencial: uma ultrassonografia e a explicação local escolhida. O desempenho do modelo fica na gestão."""

    def render(self, iid=None):
        c, repo = self.c, self.s.repo
        r = repo.imagem(iid)
        return [
            c.card(html.Div([html.Span("Imagem", className="eyebrow"),
                             dcc.Dropdown(id="iid", options=[{"label": f"{x['iid']} · {x['label'].lower()}", "value": x["iid"]} for x in repo.imagens()],
                                          value=r["iid"], clearable=False, style={"minWidth": "260px"}),
                             html.Span(id="tb-desc", className="muted sm")], className="hrow")),
            c.card(html.Div(id="tb-dx", className="dx")),
            html.Div([
                c.card(html.Div([html.Div([html.P("Explicação Visual · Ultrassonografia de Mama", className="eyebrow"), html.H3(["Onde o Modelo Olhou ", html.Span(id="tb-info")])]),
                                 html.Div([html.Div([html.Span("Método", className="ctl-label"),
                                                     dcc.Dropdown(id="rx-metodo", options=[{"label": n, "value": k} for k, n in METODOS_RX], value="gradcam",
                                                                  clearable=False, searchable=False, style={"width": "160px"})], className="xai-control")],
                                          className="xai-control-row rx-controles")], className="card-h"),
                       html.Div(id="tb-vis"),
                       html.Div(id="tb-scale"),
                       html.P(id="tb-hint", className="explanation xai-interpretation")),
                c.card(html.Div(id="tb-side")),
            ], className="g2"),
        ]


class PaginaImagemGestao(Pagina):
    """Visão de gestão: as imagens de teste, as métricas do modelo e os gráficos de desempenho."""

    def render(self):
        c, F, repo = self.c, self.s.figuras, self.s.repo
        info = repo.info_rx()
        n = info["n"]
        return [
            html.Div([html.Div([html.P("Exames de Imagem · Câncer de Mama", className="eyebrow"), html.H2("Ultrassonografias de Teste", className="big-h")]),
                      html.Span(f"{n['teste']} imagens · DenseNet121 pronta (Doerrich)", className="muted sm")], className="sec-h"),
            c.card(c.metricas_desempenho(repo.metricas_rx(), html.P(
                f"Modelo pronto, treinado pelo autor com {n['treino']} imagens do BreastMNIST. As métricas são medidas aqui nas {n['teste']} imagens de teste "
                f"({info['malignas_teste']} malignas), que o modelo não viu no treino.", className="explanation"), imagem=True),
                   cls="performance-card"),
            html.Div(id="tbands", className="bands"),
            html.Div(html.P(["Cada linha abaixo mostra a probabilidade de lesão maligna prevista pelo modelo e a cor da faixa: verde, amarelo e vermelho. "
                             "Clique numa linha para abrir a imagem com as explicações. ", c.info("faixas")]), className="hint"),
            c.card(html.Div([html.Span(className="sp"), html.Span(id="n-rx", className="tiny")], className="hrow"),
                   html.Div(id="tab-rx", className="tbl-w"),
                   html.Div(html.Button(id="more-rx", className="btn", type="button"), id="more-rx-box", className="hrow", style={"justifyContent": "center"})),
            c.card(html.H3(["Probabilidade por Rótulo ", c.info("strip")]), dcc.Graph(id="strip", figure=F.faixa_rx(), config=F.CFG)),
            html.Div(html.H2("Gráficos de Desempenho"), className="sec-h"),
            c.card(
                html.Div([html.Div([html.Span("Defina o seu gráfico:", className="ctl-label"),
                                    dcc.Dropdown(id="rx-perf-view", options=[{"label": "Curva ROC", "value": "roc"}, {"label": "Matriz de confusão", "value": "matriz"}],
                                                 value="roc", clearable=False, searchable=False, style={"width": "230px"})], className="xai-control")],
                         className="performance-header perf-esquerda"),
                html.Div(id="rx-perf", className="performance-view"), cls="performance-card"),
        ]
