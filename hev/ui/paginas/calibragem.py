"""Dados clínicos: calibragem do modelo (variáveis, validação, hiperparâmetros de cada modelo e faixas de risco)."""
from dash import dcc, html

from hev.dominio.formatacao import FaixaRisco
from hev.dominio.formatacao import Formatador as fmt
from hev.modelos.configuracao import ConfigTreino
from hev.ui.paginas.base import Pagina


class PaginaCalibragem(Pagina):

    def render(self):
        reg = self.s.registro
        cfg = reg.config
        return [
            html.Div([html.P(className="just", children=["Aqui você pode alterar informações de como os três modelos são treinados. Os ajustes valem para todo o painel "
                              "(gestão, assistencial e futuras explicações) até serem alterados de novo ou restaurados. "
                              "As métricas são sempre medidas em pacientes que o modelo não viu no treino."])],
                     className="hint"),
            dcc.Store(id="cal-vars", data=list(cfg.variaveis)),
            self._titulo("1. Variáveis Previsoras"),
            self._variaveis(),
            self._titulo("2. Validação"),
            self._validacao(cfg.dobras),
            self._titulo("3. Parâmetros de Cada Modelo"),
            html.Div([self._modelo(c, cfg.de(c.chave)) for c in reg.CLASSES], className="cal-modelos"),
            html.Div([
                html.Button("Aplicar e Retreinar", id="cal-aplicar", className="btn pri", type="button"),
                html.Button("Restaurar Padrão", id="cal-padrao", className="btn", type="button"),
                html.Span(id="cal-pend", className="cal-pend"),
            ], className="hrow cal-acoes"),
            self._titulo("Comparação dos Modelos"),
            self.c.card(html.P("Desempenho de cada modelo com a configuração atual. Depois de aplicar, as setas mostram a diferença em relação à configuração anterior. "
                               "Escolha o modelo na visão de gestão.", className="explanation just"),
                        dcc.Loading(html.Div([html.Div(id="cal-status", className="cal-status"), html.Div(id="cal-tabela", className="tbl-w")]),
                                    type="dot", color="#2F6BEA")),
            self._titulo("Faixas de Risco Atuais"),
            self.c.card(html.P([FaixaRisco.descricao(), " A justificativa completa está nos Metadados."], className="explanation just")),
        ]

    @staticmethod
    def _titulo(texto, nota=None):
        return html.Div([html.H2(texto), html.Span(nota, className="muted sm") if nota else None], className="sec-h")

    # ---------------------------------------------------------------- variáveis
    def _variaveis(self):
        lista = lambda element_id, titulo, contador: html.Div([
            html.Div([html.B(titulo), html.Span(id=contador, className="tiny")], className="tl-h"),
            dcc.Checklist(id=element_id, options=[], value=[], className="tl-lista", labelClassName="tl-item"),
        ], className="tl-caixa")
        botao = lambda element_id, texto, titulo: html.Button(texto, id=element_id, className="btn tl-btn", type="button", title=titulo, **{"aria-label": titulo})
        return self.c.card(
            html.P("Defina quais variáveis preditoras serão usadas no modelo. Abaixo, marque a variável desejada e a mova com a seta.", className="explanation just"),
            html.Div([
                lista("cal-disp", "Disponíveis", "cal-n-disp"),
                html.Div([botao("cal-add", "›", "Usar as marcadas"), botao("cal-add-all", "»", "Usar todas"),
                          botao("cal-rem", "‹", "Retirar as marcadas"), botao("cal-rem-all", "«", "Retirar todas")], className="tl-meio"),
                lista("cal-usa", "Usadas pelos modelos", "cal-n-usa"),
            ], className="tl"),
            html.Div(id="cal-vars-msg", className="cal-msg"),
        )

    # ---------------------------------------------------------------- validação
    def _validacao(self, dobras):
        return self.c.card(
            html.Div([html.Span("Número de partes (folds)", className="ctl-label"),
                      dcc.RadioItems(id="cal-dobras", options=[{"label": str(k), "value": k} for k in ConfigTreino.DOBRAS], value=dobras,
                                     className="seg", inline=True),
                      html.Span(id="cal-dobras-txt", className="sm")], className="hrow"),
            html.P("Os pacientes são divididos em partes. Em cada rodada, o modelo treina com todas as partes menos uma e é testado na que ficou de fora. "
                   "Ao final, cada paciente foi testado uma vez, por um modelo que não o viu. Por isso a proporção de treino e teste é definida pelo número de partes.",
                   className="explanation just"),
        )

    # ---------------------------------------------------------------- hiperparâmetros
    def _modelo(self, classe, valores):
        blocos = []
        for h in classe.HIPER:
            valor = valores.get(h.param, h.padrao)
            padrao = next((r for v, r in h.opcoes if v == h.padrao), None) if h.opcoes else fmt.nf(h.padrao)
            blocos.append(html.Div([
                html.Div([html.Span(h.rotulo, className="cal-p-nome"), html.Span(f"padrão: {padrao}", className="tiny")], className="cal-p-h"),
                self._controle(classe.chave, h, valor),
                html.P(h.ajuda, className="cal-p-ajuda just"),
            ], className="cal-p"))
        return self.c.card(html.H3(classe.nome), *blocos, cls="cal-modelo")

    @staticmethod
    def _controle(m, h, valor):
        element_id = {"t": "hp", "m": m, "p": h.param}
        if h.opcoes:
            return dcc.RadioItems(id=element_id, options=[{"label": r, "value": v} for v, r in h.opcoes], value=valor, className="seg", inline=True)
        marcas = {int(h.minimo): str(int(h.minimo)), int(h.maximo): str(int(h.maximo))}
        return dcc.Slider(id=element_id, min=h.minimo, max=h.maximo, step=h.passo, value=valor, marks=marcas, updatemode="mouseup",
                          tooltip={"placement": "bottom", "always_visible": True})
