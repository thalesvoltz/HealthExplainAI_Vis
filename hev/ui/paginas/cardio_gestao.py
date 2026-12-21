"""Dados clínicos, visão de gestão: todos os pacientes e a população."""
from dash import dcc, html

from hev.ui.paginas.base import Pagina


class PaginaCardioGestao(Pagina):

    def render(self, modelo=None):
        c, F = self.c, self.s.figuras
        return [
            html.Div(html.H2("Determine o Modelo de Machine Learning:", className="pick-h"), className="sec-h"),
            c.card(c.recolhivel("Modelo e Métricas de Performance"),
                   html.Div([
                       dcc.RadioItems(id="modelo-g", options=[{"label": n, "value": k} for k, n in self.s.registro.NOMES.items()],
                                      value=self.s.registro.valida(modelo), className="model-options", inline=False),
                   ], className="hrow modelbar"),
                   html.Div(id="g-metricas", className="performance-metrics"), cls="performance-card foldable"),
            html.Div(id="bands", className="bands"),
            html.Div([html.P(["Cada linha abaixo mostra o risco previsto pelo modelo de classificação escolhido e a cor da faixa: verde, amarelo e vermelho. Clique numa linha para abrir a análise individual. Caso ache necessário, recalibre o range de agrupamento dos riscos no botão ao lado. ", c.info("faixas")]),
                      dcc.Link("Calibrar Modelo", href="/calibragem/cardio", className="btn ghost btn-mini", title="Ajustar variáveis, validação e parâmetros dos modelos")],
                     className="hint hint-acao"),
            c.card(html.Div([dcc.Input(id="busca", type="text", placeholder="Buscar por ID…", debounce=False, style={"width": "180px"}),
                             html.Label("Sexo", className="sm"),
                             dcc.Dropdown(id="sx", options=[{"label": "Todos", "value": "todos"}, {"label": "Feminino", "value": "0"}, {"label": "Masculino", "value": "1"}],
                                          value="todos", clearable=False, searchable=False, style={"width": "150px"}),
                             html.Span(className="sp"), html.Span(id="n-lista", className="tiny")], className="hrow"),
                   html.Div(id="tab-pac", className="tbl-w"),
                   html.Div(html.Button(id="more", className="btn", type="button"), id="more-box", className="hrow", style={"justifyContent": "center"})),
            html.Div([html.H2("Visão da População"), html.Span(id="pop-cap", className="muted sm")], className="sec-h"),
            c.card(html.H3(["Desfecho por Faixa de Risco ", c.info("desfecho")]), dcc.Graph(id="g-desf", config=F.CFG),
                   html.Div(id="g-desf-txt", className="explanation desf-txt")),
            c.card(html.Div([html.H3(["Fatores que Mais Pesam na População ", c.info("fatores")]), html.Span("Summary plot do SHAP · cada ponto é um paciente", className="tiny")], className="card-h"),
                   c.ampliavel(html.Img(id="g-fat", className="pop-img", alt="Summary plot do SHAP: efeito de cada variável em cada paciente da base"), classe="pop-zoom"),
                   html.Div(id="g-fat-txt"), cls="pop-card"),
            # Desempenho do modelo como um todo (todos os pacientes): fica na gestão, não na tela do paciente.
            html.Div(html.H2("Gráficos de Desempenho"), className="sec-h"),
            c.card(
                html.Div([html.Div([html.Span("Defina o seu gráfico:", className="ctl-label"),
                                    dcc.Dropdown(id="perf-view", options=[{"label": "Curva ROC", "value": "roc"}, {"label": "Calibração", "value": "calib"},
                                                                          {"label": "Matriz de confusão", "value": "matriz"}],
                                                 value="roc", clearable=False, searchable=False, style={"width": "230px"})], className="xai-control")],
                         className="performance-header perf-esquerda"),
                html.Div(id="perf", className="performance-view"), cls="performance-card"),
        ]
