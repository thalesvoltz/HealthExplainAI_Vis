"""Dados clínicos, visão assistencial: um paciente, explicação, simulação e desempenho."""
from dash import dcc, html

from hev.dominio import variaveis as V
from hev.ui.paginas.base import Pagina


class PaginaCardio(Pagina):

    def render(self, pid=None, modelo=None):
        c, repo, F = self.c, self.s.repo, self.s.figuras
        p = repo.paciente_ou_primeiro(pid)
        return [
            # O modelo é escolhido na visão de gestão; aqui ele só é lido (guardado num Store da página).
            dcc.Store(id="modelo", data=self.s.registro.valida(modelo)),
            self._titulo("Paciente"),
            html.Div([
                c.card(html.Div([
                    html.Div([html.Div([html.Span(id="sim-chip")], className="hrow"),
                              html.Div([dcc.Dropdown(id="pid", options=[{"label": r["pid"], "value": r["pid"]} for r in repo.pacientes()],
                                                     value=p["pid"], clearable=False, style={"width": "130px"})], className="pt-sel"),
                              html.Div(id="pt-desc", className="patient-details")]),
                    html.Div(id="risk-box", className="risk"),
                ], className="pt")),
            ], className="top-clinical-grid sem-modelo"),
            self._titulo(["Contribuição das Variáveis para a Previsão ", html.Span(id="xai-info")]),
            self._explicacao(),
            self._titulo(["Simulação de Cenários (what-if) ", c.info("whatif")],
                         html.Button("Restaurar", id="wi-reset", className="btn ghost", type="button")),
            self._simulacao(p),
            self._titulo("Gráficos de Desempenho"),
            self._desempenho(),
        ]

    @staticmethod
    def _titulo(texto, direita=None):
        """Título de seção fora do cartão (mesmo estilo de "Visão da População" na gestão), com algo opcional à direita."""
        return html.Div([html.H2(texto), direita], className="sec-h")

    def _explicacao(self):
        return self.c.card(
            html.Div([
                html.Div([
                    html.Div([html.Span("Método", id="xai-label", className="ctl-label"),
                              dcc.Dropdown(id="xai", options=[{"label": "SHAP", "value": "shap"}, {"label": "LIME", "value": "lime"}],
                                           value="shap", clearable=False, searchable=False, style={"width": "180px"})], className="xai-control"),
                    html.Div([html.Span("Visualização", className="ctl-label"),
                              # só explicações locais: esta página é sobre o paciente atual
                              dcc.Dropdown(id="shapv", options=[{"label": "Force plot", "value": "force"},
                                                                {"label": "Bar plot", "value": "bar"},
                                                                {"label": "Waterfall plot", "value": "waterfall"}],
                                           value="force", clearable=False, searchable=False, style={"width": "210px"})], id="shapv-box", className="xai-control"),
                    html.Div([html.Span("Visualização", className="ctl-label"),
                              dcc.Dropdown(id="limev", options=[{"label": "Bar plot", "value": "bar"},
                                                                {"label": "Explanation plot", "value": "html"}],
                                           value="bar", clearable=False, searchable=False, style={"width": "210px"})],
                             id="limev-box", className="xai-control", style={"display": "none"}),
                ], className="xai-control-row")], className="xai-header"),
            html.P(id="xai-cap", className="tiny"),
            dcc.Loading([self.c.ampliavel(html.Img(id="xai-img", className="xai-img", alt="Gráfico de explicação"), classe="xai-zoom"),
                         # explanation plot do LIME: HTML da própria biblioteca (com o JavaScript dela), num quadro isolado
                         html.Iframe(id="xai-html", className="xai-html", title="Explicação LIME", style={"display": "none"})],
                        type="dot", color="#2F6BEA"),
            html.Div(id="xai-foot", className="xai-foot"), id="xai-card")

    def _simulacao(self, p):
        c = self.c
        usadas = set(self.s.registro.variaveis)  # só as variáveis que os modelos usam (página Calibragem do Modelo)
        numericas = [html.Div([
            html.Label([V.NOME[f], html.Output(id={"t": "wl", "f": f})], htmlFor=f"wn-{f}"),
            dcc.Slider(id={"t": "wn", "f": f}, min=V.RANGE[f][0], max=V.RANGE[f][1], step=V.RANGE[f][2], value=float(p[f]), marks=None, updatemode="mouseup"),
            html.Small(id={"t": "wp", "f": f}),
        ], className="wi-r") for f in V.NUMF if f in usadas]
        categoricas = [html.Div([html.Label(V.NOME[f]),
                                 dcc.Dropdown(id={"t": "wc", "f": f}, options=[{"label": t, "value": k} for k, t in V.CAT[f].items()],
                                              value=int(p[f]), clearable=False, searchable=False)], className="wi-r") for f in V.CATF if f in usadas]
        fora = [V.NOME[f] for f in V.FEATS if f not in usadas]
        aviso = html.P([f"Os modelos foram calibrados sem {len(fora)} variáve{'l' if len(fora) == 1 else 'is'} ({', '.join(fora)}), que não aparece{'' if len(fora) == 1 else 'm'} aqui. ",
                        dcc.Link("Calibragem do Modelo", href="/calibragem/cardio")], className="tiny") if fora else None
        return c.card(
            html.P("Altere uma ou mais características para observar como altera a previsão do modelo. "
                   "Esta é uma simulação de associação, não previsão do efeito de uma intervenção ou tratamento.", className="explanation"),
            aviso,
            html.Div(id="wi-res", className="wi-res"),
            html.Div(numericas, className="wi wi-num"), html.Div(categoricas, className="wi wi-sel"),
            html.Div([html.Button("Salvar Cenário", id="save", className="btn", type="button"),
                      html.Button("Exportar CSV", id="export", className="btn ghost", type="button")], className="hrow"),
            html.Div(id="hist-box"), id="whatif")

    def _desempenho(self):
        return self.c.card(
            html.Div([
                html.Div([
                    html.Span("Defina o seu gráfico:", className="ctl-label"),
                    dcc.Dropdown(id="perf-view", options=[{"label": "Curva ROC", "value": "roc"}, {"label": "Calibração", "value": "calib"},
                                                          {"label": "Matriz de confusão", "value": "matriz"}],
                                 value="roc", clearable=False, searchable=False, style={"width": "230px"}),
                ], className="xai-control"),
            ], className="performance-header perf-esquerda"),
            html.Div(id="perf", className="performance-view"),  # a tabela de métricas fica só na visão de gestão
            cls="performance-card")
