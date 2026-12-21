"""Exames de imagem (câncer de mama em ultrassonografia): uma imagem com Grad-CAM, SHAP ou LIME (assistencial) e todas as imagens de teste (gestão)."""
from dash import dcc, html

from hev.dominio.formatacao import FaixaRisco
from hev.ui.paginas.base import Pagina

METODOS_RX = [("gradcam", "Grad-CAM"), ("shap", "SHAP"), ("lime", "LIME")]


class PaginaImagem(Pagina):
    """Visão assistencial: uma ultrassonografia e a explicação local escolhida. O desempenho do modelo fica na gestão."""

    def render(self, iid=None):
        c, repo = self.c, self.s.repo
        r = repo.imagem(iid)
        return [
            # Mesmo cartão de paciente dos dados clínicos: seletor e detalhes à esquerda, risco previsto à direita.
            html.Div([html.H2("Paciente")], className="sec-h"),
            html.Div([
                c.card(html.Div([
                    html.Div([html.Div([dcc.Dropdown(id="iid", options=[{"label": x["iid"], "value": x["iid"]} for x in repo.imagens()],
                                                     value=r["iid"], clearable=False, style={"width": "130px"})], className="pt-sel"),
                              html.Div(id="tb-desc", className="patient-details")]),
                    html.Div(id="tb-dx", className="risk"),
                ], className="pt")),
            ], className="top-clinical-grid sem-modelo"),
            # Título fora do cartão, como "Contribuição das Variáveis para a Previsão" nos dados clínicos.
            html.Div([html.H2(["Contribuição das Regiões para a Previsão ", html.Span(id="tb-info")])], className="sec-h"),
            html.Div([
                c.card(html.Div([html.Div([html.Div([html.Span("Método", className="ctl-label"),
                                                     dcc.Dropdown(id="rx-metodo", options=[{"label": n, "value": k} for k, n in METODOS_RX], value="gradcam",
                                                                  clearable=False, searchable=False, style={"width": "160px"})], className="xai-control")],
                                          className="xai-control-row rx-controles")], className="card-h"),
                       html.Div(id="tb-vis"),
                       html.Div(id="tb-scale"),
                       html.P(id="tb-hint", className="explanation xai-interpretation")),
            ]),
        ]


class PaginaImagemGestao(Pagina):
    """Visão de gestão: as imagens de teste, as métricas do modelo e os gráficos de desempenho."""

    @staticmethod
    def _texto_desfecho(imagens):
        """Leitura do gráfico "Desfecho por Faixa de Risco", no mesmo formato da gestão dos dados clínicos."""
        conta = {}
        for k in ("alto", "mod", "baixo"):
            g = [r for r in imagens if FaixaRisco.de(r["p"] * 100).k == k]
            conta[k] = (len(g), sum(int(r["target"]) for r in g))
        em_10 = lambda n, d: round(10 * d / n) if n else 0

        def proporcao(n, d):
            x = em_10(n, d)
            return "praticamente todas" if x >= 10 else "quase nenhuma" if x <= 0 else f"cerca de {x} em cada 10"

        eram = lambda d: f"{d} {'era' if d == 1 else 'eram'}"
        item = lambda cor, classe, texto: html.Li([html.B(cor, className=f"desf-cor {classe}"), " ", texto])
        n, d = conta["alto"]
        x = em_10(n, d)
        leitura = ("quando o modelo diz vermelho, quase sempre acerta." if x >= 9 else
                   "quando o modelo diz vermelho, acerta na maioria das vezes." if x >= 7 else
                   "o vermelho erra com frequência: muitas dessas lesões não eram malignas.")
        itens = [item(f"Vermelho, {n} imagens:", "c-alto", f"{eram(d)} de lesão maligna, {proporcao(n, d)}. Ou seja, {leitura}")]
        n, d = conta["mod"]
        itens.append(item(f"Amarelo, {n} imagens:", "c-mod", f"{eram(d)} de lesão maligna, {proporcao(n, d)}. Aqui o modelo fica em cima do muro: "
                                                             "olhando só o risco, não dá para saber qual lesão é maligna."))
        n, d = conta["baixo"]
        itens.append(item(f"Verde, {n} imagens:", "c-baixo",
                          (f"{eram(d)} de lesão maligna mesmo assim. {'É uma lesão' if d == 1 else 'São lesões'} que o modelo classificou como baixo risco e que "
                           f"{'poderia' if d == 1 else 'poderiam'} deixar de ser {'investigada' if d == 1 else 'investigadas'}. Este é o número que mais merece atenção.") if d else
                          "nenhuma era de lesão maligna. O verde não deixou passar nenhuma lesão maligna."))
        return [html.P("Este gráfico mostra se as cores acertam. Para cada cor, conferimos no rótulo da base quantas imagens eram de lesão maligna de verdade."),
                html.Ul(itens)]

    def render(self):
        c, F, repo = self.c, self.s.figuras, self.s.repo
        return [
            # Mesmo bloco da gestão dos dados clínicos: título, cartão recolhível com o modelo e as métricas.
            html.Div(html.H2("Determine o Modelo de Deep Learning:", className="pick-h"), className="sec-h"),
            c.card(c.recolhivel("Modelo e Métricas de Performance"),
                   html.Div([dcc.RadioItems(id="modelo-rx", options=[{"label": "DenseNet121", "value": "densenet121"}], value="densenet121",
                                            className="model-options", inline=False)], className="hrow modelbar"),
                   html.Div(c.metricas_desempenho(repo.metricas_rx(), imagem=True), className="performance-metrics"),
                   cls="performance-card foldable"),
            html.Div(id="tbands", className="bands"),
            html.Div(html.P(["Cada linha abaixo mostra a probabilidade de lesão maligna prevista pelo modelo e a cor da faixa: verde, amarelo e vermelho. "
                             "Clique numa linha para abrir a imagem com as explicações. ", c.info("faixas")]), className="hint"),
            c.card(html.Div([html.Span(className="sp"), html.Span(id="n-rx", className="tiny")], className="hrow"),
                   html.Div(id="tab-rx", className="tbl-w"),
                   html.Div(html.Button(id="more-rx", className="btn", type="button"), id="more-rx-box", className="hrow", style={"justifyContent": "center"})),
            html.Div(html.H2("Visão da População"), className="sec-h"),
            c.card(html.H3(["Desfecho por Faixa de Risco ", c.info("desfecho_rx")]), dcc.Graph(id="rx-desf", figure=F.desfecho_faixa_rx(repo.imagens()), config=F.CFG),
                   html.Div(self._texto_desfecho(repo.imagens()), className="explanation desf-txt")),
            html.Div(html.H2("Gráficos de Desempenho"), className="sec-h"),
            c.card(
                html.Div([html.Div([html.Span("Defina o seu gráfico:", className="ctl-label"),
                                    dcc.Dropdown(id="rx-perf-view", options=[{"label": "Curva ROC", "value": "roc"}, {"label": "Matriz de confusão", "value": "matriz"}],
                                                 value="roc", clearable=False, searchable=False, style={"width": "230px"})], className="xai-control")],
                         className="performance-header perf-esquerda"),
                html.Div(id="rx-perf", className="performance-view"), cls="performance-card"),
        ]
