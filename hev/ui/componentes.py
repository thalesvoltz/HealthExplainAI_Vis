"""Componentes visuais reutilizados pelas páginas (cartões, etiquetas, ícones de ajuda, tabelas)."""
import itertools

import dash_bootstrap_components as dbc
from dash import dcc, html

from hev.dominio.formatacao import FaixaRisco
from hev.dominio.formatacao import Formatador as fmt
from hev.ui.textos import ICON, INFO


class Componentes:
    """Fábrica dos elementos Dash compartilhados. Mantém um contador para os IDs únicos dos popovers."""

    def __init__(self):
        self._ids = itertools.count(1)

    def info(self, chave):
        """Ícone (i) com o popover de ajuda."""
        element_id = f"info-{chave}-{next(self._ids)}"
        titulo, texto = INFO[chave]
        texto = texto() if callable(texto) else texto  # textos que dependem de valores atuais (ex.: faixas de risco)
        return html.Span([
            html.Button("i", id=element_id, className="info", type="button", **{"aria-label": f"Como interpretar: {titulo}"}),
            dbc.Popover([dbc.PopoverHeader(titulo), dbc.PopoverBody(texto)], target=element_id, trigger="hover focus", placement="bottom"),
        ])

    @staticmethod
    def chip(p, texto=None, classe=None, area="cardio"):
        """Etiqueta colorida da faixa de risco (p em %; area: cardio ou mama, cada uma com seus limites)."""
        faixa = FaixaRisco.de(p, area)
        return html.Span([html.I(), texto or faixa.t], className=f"chip {classe or faixa.cls}")

    @staticmethod
    def card(*children, cls="", **atributos):
        return html.Section(list(children), className=f"card {cls}", **atributos)

    @staticmethod
    def seg(element_id, opcoes, valor):
        """Controle segmentado (botões de opção lado a lado)."""
        return dcc.RadioItems(id=element_id, options=[{"label": rot, "value": op} for op, rot in opcoes], value=valor, className="seg", inline=True)

    @staticmethod
    def svg(caminho):
        fonte = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
                 f"stroke='%234A5666' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'><path d='{caminho}'/></svg>")
        return html.Img(src=fonte, className="ico", alt="")

    @classmethod
    def recolhivel(cls, rotulo):
        """Barra com o botão de recolher/expandir o cartão em que está (assets/recolher.js). `rotulo` aparece só com o cartão recolhido."""
        return html.Div([html.Button(cls.svg("M6 9l6 6 6-6"), className="fold-btn", type="button", title="Recolher",
                                     **{"aria-label": "Recolher ou expandir", "aria-expanded": "true"}),
                         html.Span(rotulo, className="fold-label")], className="fold-bar")

    @classmethod
    def lupa(cls):
        """Botão de ampliar. Fica dentro de um elemento `.zoomable`; o assets/zoom.js abre as imagens dele em tela cheia."""
        return html.Button(cls.svg(ICON["zoom"]), className="zoom-btn", type="button", title="Ampliar imagem", **{"aria-label": "Ampliar imagem"})

    @classmethod
    def ampliavel(cls, *filhos, classe=""):
        """Envolve imagens num bloco com a lupa no canto superior direito."""
        return html.Div([*filhos, cls.lupa()], className=f"zoomable {classe}".strip())

    @staticmethod
    def link(texto, url):
        return html.A(texto, href=url, target="_blank", rel="noopener")

    @staticmethod
    def descricao(pares):
        """Lista de definição (termo: valor)."""
        return html.Dl(sum([[html.Dt(k), html.Dd(v)] for k, v in pares], []), className="meta")

    def metricas_desempenho(self, r, nota=None, imagem=False):
        """Lista Métrica | Valor | Interpretação do modelo escolhido (r = RegistroModelos.metricas). A interpretação usa os valores dele.
        `nota`: linha com a configuração de treino (calibragem) mostrada abaixo do título.
        `imagem`: textos para ultrassonografias de mama e sem o botão de calibragem."""
        n = lambda k: round(100 * r[k])
        if imagem:
            itens = [
                ("Acurácia", "acc", f"Acerta cerca de {n('acc')} de cada 100 imagens."),
                ("Precisão", "prec", f"De cada 100 imagens que o modelo aponta como malignas, cerca de {n('prec')} são malignas de fato."),
                ("Recall", "sens", f"Encontra cerca de {n('sens')} de cada 100 lesões malignas e deixa passar {100 - n('sens')}."),
                ("F1 Score", "f1", "Equilíbrio entre Precisão e Recall: só é alto quando os dois são altos."),
                ("AUC-ROC", "auc", "Capacidade de separar imagens malignas das benignas ou normais: 50% equivale ao acaso e 100% à separação perfeita."),
            ]
        else:
            itens = [
                ("Acurácia", "acc", f"Acerta cerca de {n('acc')} de cada 100 classificações."),
                ("Precisão", "prec", f"De cada 100 pacientes que o modelo aponta como doentes, cerca de {n('prec')} têm a doença de fato."),
                ("Recall", "sens", f"Encontra cerca de {n('sens')} de cada 100 pacientes com doença e deixa passar {100 - n('sens')}."),
                ("F1 Score", "f1", "Equilíbrio entre Precisão e Recall: só é alto quando os dois são altos."),
                ("AUC-ROC", "auc", "Capacidade de separar pacientes com e sem doença: 50% equivale ao acaso e 100% à separação perfeita."),
            ]
        cabecalho = html.Div([html.Div("Métrica", className="performance-metric-name"), html.Div("Valor", className="performance-metric-value"),
                              html.Div("Interpretação", className="performance-metric-description")], className="performance-metric-row performance-metric-heading")
        linhas = [html.Div([html.Div(rot, className="performance-metric-name"), html.Div(fmt.pct(100 * r[k], 1), className="performance-metric-value"),
                            html.Div(desc, className="performance-metric-description")], className="performance-metric-row") for rot, k, desc in itens]
        botao = None if imagem else dcc.Link("Calibrar Modelo", href="/calibragem/cardio", className="btn ghost btn-mini", title="Abrir a calibragem do modelo")
        titulo = html.Div([html.H3(["Métricas de Performance do Algoritmo: ", self.info("metricas_rx" if imagem else "metricas")]), botao], className="metric-title")
        return html.Div([titulo, nota, html.Div([cabecalho, *linhas], className="performance-metric-list")])

    @staticmethod
    def matriz_confusao(linhas, rotulos):
        neg, pos = rotulos
        n = lambda real, prev: next((x["n"] for x in linhas if x["real"] == real and x["previsto"] == prev), 0)
        vp, fn, fp, vn = n(pos, pos), n(pos, neg), n(neg, pos), n(neg, neg)
        celula = lambda valor, sigla, ok: html.Div([str(valor), html.Small(sigla)], className=f"c {'ok' if ok else 'bad'}")
        return html.Div([
            html.Div([html.Span(), html.Span(["Previsto", html.Br(), pos.lower()], className="tiny"), html.Span(["Previsto", html.Br(), neg.lower()], className="tiny"),
                      html.Span(pos, className="tiny"), celula(vp, "VP", 1), celula(fn, "FN", 0),
                      html.Span(neg, className="tiny"), celula(fp, "FP", 0), celula(vn, "VN", 1)], className="cm"),
            html.P(f"Recall {fmt.pct(100 * vp / (vp + fn or 1))} · Precisão {fmt.pct(100 * vp / (vp + fp or 1))} · n = {vp + fn + fp + vn}", className="sm muted"),
        ])

    # (chave, nome da métrica, chave da ajuda em INFO), na ordem usada em todo o app
    METRICAS = [("acc", "Acurácia", "m_acc"), ("prec", "Precisão", "m_prec"), ("sens", "Recall", "m_sens"), ("f1", "F1 Score", "m_f1"),
                ("auc", "AUC-ROC", "m_auc")]

    def tabela_colunas(self, colunas):
        """Tabela Métrica × colunas (ex.: fontes de imagem). `colunas` = [(título, {chave: valor de 0 a 1 ou None})]."""
        cab = html.Tr([html.Th("Métrica")] + [html.Th(t) for t, _ in colunas])
        valor = lambda v: fmt.pct(100 * v, 1) if v is not None else "—"
        linhas = [html.Tr([html.Td(html.Span([html.B(nome), " ", self.info(ajuda)], className="cal-th"))]
                          + [html.Td(valor(vals.get(k)), className="n") for _, vals in colunas]) for k, nome, ajuda in self.METRICAS]
        return html.Div(html.Table([html.Thead(cab), html.Tbody(linhas)], className="cal-tab"), className="tbl-w")

    def bandas(self, riscos, selecionada, tipo, unidade, area="cardio"):
        """Cartões clicáveis com a contagem de cada faixa de risco."""
        cont = {"alto": 0, "mod": 0, "baixo": 0}
        for p in riscos:
            cont[FaixaRisco.de(p, area).k] += 1
        cor = {"alto": "var(--crit)", "mod": "var(--warn)", "baixo": "var(--ok)"}
        return [html.Button([html.Span([html.I(), t], className=f"chip {FaixaRisco.da_chave(k, area).cls}"), html.Span(str(cont[k]), className="v num", style={"color": cor[k]}),
                             html.Span(f"{fmt.pct(100 * cont[k] / (len(riscos) or 1))} {unidade}", className="tiny")],
                            id={"t": tipo, "k": k}, title="Clique para filtrar a lista", className="band" + (" on" if selecionada == k else ""), type="button") for k, t in FaixaRisco.rotulos(area)]
