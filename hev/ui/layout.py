"""Estrutura fixa da página: estado da sessão, menu lateral, cabeçalho e janela do assistente."""
import dash_bootstrap_components as dbc
from dash import dcc, html

from hev.ui.textos import ICON, LOGO


class LayoutPrincipal:
    """O conteúdo de cada rota é trocado dentro de `#content` pelo callback de navegação."""

    def __init__(self, componentes, modelo_padrao):
        self.c = componentes
        self._modelo_padrao = modelo_padrao

    def montar(self):
        return html.Div([*self._estado(), html.Div([self._menu(), self._principal()], className="app"), self._chat()])

    def _estado(self):
        return [
            dcc.Location(id="url"),
            dcc.Store(id="st-pid", data="P001", storage_type="session"),
            dcc.Store(id="st-iid", data="RT0015", storage_type="session"),
            dcc.Store(id="st-mod", data=self._modelo_padrao, storage_type="session"),
            dcc.Store(id="st-wi", data=None),
            dcc.Store(id="st-cen", data=None),
            dcc.Store(id="st-hist", data=[], storage_type="session"),
            dcc.Store(id="st-chat", data=[], storage_type="session"),
            dcc.Store(id="st-band", data=None),
            dcc.Store(id="st-tband", data=None),
            dcc.Store(id="st-more", data=25),
            dcc.Download(id="dl"),
        ]

    def _menu(self):
        svg = self.c.svg
        return html.Aside([
            html.Div([html.Span(html.Img(src=LOGO, alt=""), className="logo"), html.B("HealthExplainAI Vis")], className="brand"),
            html.Nav([
                html.Div([
                    dcc.Link([svg(ICON["cardio"]), html.Span("Dados Clínicos")], href="/", id="nav-cardio", className="nav-link"),
                    dcc.Link([svg(ICON["meta"]), html.Span("Metadados")], href="/metadados/cardio", id="nav-meta-cardio", className="nav-link nav-sub-link"),
                    dcc.Link([svg(ICON["calib"]), html.Span("Calibragem do Modelo")], href="/calibragem/cardio", id="nav-calib-cardio", className="nav-link nav-sub-link"),
                ], className="nav-group"),
                html.Div([
                    dcc.Link([svg(ICON["tb"]), html.Span("Exames de Imagem")], href="/imagem", id="nav-tb", className="nav-link"),
                    dcc.Link([svg(ICON["meta"]), html.Span("Metadados")], href="/metadados/imagem", id="nav-meta-imagem", className="nav-link nav-sub-link"),
                ], className="nav-group"),
            ], id="nav"),
            html.Div([
                html.P("Evidência Médica", className="side-h"),
                html.Button([svg(ICON["ext"]), html.Span("OpenEvidence")], id="ext-oe", className="nav-link", type="button"),
                html.Button([svg(ICON["ext"]), html.Span("UpToDate")], id="ext-utd", className="nav-link", type="button"),
                html.P("Abrem o site numa janela ao lado (sem API).", className="side-note"),
            ], className="side-sec"),
            html.Div([
                html.B([svg(ICON["chat"]), " Dashboard Conversacional"]),
                html.P("Tire aqui suas dúvidas específicas com o agente de IA."),
                html.Button("Perguntar", id="open-chat", className="btn pri", type="button"),
            ], className="side-ai"),
        ], className="side")

    def _principal(self):
        return html.Div([
            html.Header([
                html.Div([html.Small(id="eyebrow"), html.B(id="vtitle")], className="where"),
                html.Div([html.Span("Visão", className="ctl-label"), self.c.seg("perfil", [("gestao", "Gestão"), ("assist", "Assistencial")], "gestao")],
                         id="ctrls", className="ctrls"),
            ], className="topbar"),
            html.Main(id="content", className="content"),
        ], className="main")

    @staticmethod
    def _chat():
        return dbc.Modal([
            dbc.ModalHeader(dbc.ModalTitle([html.Span("Assistente IA · Claude"), html.Small(id="chat-ctx", className="tiny d-block")])),
            dbc.ModalBody(html.Div([
                html.P("Assistente com RAG (geração aumentada por recuperação): a cada pergunta, o Claude consulta o modelo e os dados desta ferramenta (pacientes, radiografias, SHAP, LIME, Grad-CAM e métricas) e responde só com o que encontrou. Não usa conhecimento médico externo.", className="note"),
                html.Div(id="chat-off", className="warn-t"),
                dcc.Loading(html.Div(id="chat-log", className="log"), type="dot", color="#2F6BEA"),
                html.Div(id="chips", className="chips"),
                html.Div([dcc.Textarea(id="q", placeholder="Ex.: por que o risco deste paciente está nesse nível?", rows=2),
                          html.Button("Perguntar", id="send", className="btn pri", type="button")], className="ask"),
                html.Button("Nova Conversa", id="chat-new", className="lnk", type="button"),
            ], className="dlg-p")),
        ], id="chat-modal", size="lg", centered=True, scrollable=True)
