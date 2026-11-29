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
                      # A tela para o médico definir as faixas ainda será feita; por enquanto leva aos metadados.
                      dcc.Link("Calibrar Modelo", href="/metadados/cardio", className="btn ghost btn-mini", title="Definir as faixas de risco")],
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
            html.Div([
                c.card(html.Div([html.H3(["Distribuição do Risco Previsto ", c.info("dist")]), html.Span("Pacientes por faixa de 10 p.p.", className="tiny")], className="card-h"),
                       dcc.Graph(id="g-dist", config=F.CFG, className="pop-graf"), cls="pop-card"),
                c.card(html.Div([html.H3(["Fatores que Mais Pesam na População ", c.info("fatores")]), html.Span(["Média do |SHAP| ", c.info("shap_media")], className="tiny")], className="card-h"),
                       html.Div(html.Img(id="g-fat", className="pop-img", alt="Gráfico de barras do SHAP: peso médio de cada variável"), className="pop-zoom"),
                       cls="pop-card"),
            ], className="g2"),
        ]
