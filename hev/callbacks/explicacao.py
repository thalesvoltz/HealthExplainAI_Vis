"""Explicabilidade individual (SHAP, LIME, árvore) e desempenho do modelo de classificação."""
from dash import Input, Output, State, dcc, html, no_update

from hev.callbacks.base import GrupoCallbacks
from hev.dominio.formatacao import Formatador as fmt
from hev.ui.textos import INFO

ESCONDE = {"display": "none"}


class CallbacksExplicacao(GrupoCallbacks):

    METODOS = [{"label": "SHAP", "value": "shap"}, {"label": "LIME", "value": "lime"}]

    def registrar(self):
        self.app.callback(Output("xai", "options"), Output("xai", "value"), Output("xai-label", "children"),
                          Input("modelo", "data"), State("xai", "value"))(self.opcoes_metodo)
        self.app.callback(Output("xai-img", "src"), Output("xai-img", "className"), Output("xai-img", "style"),
                          Output("xai-graph", "figure"), Output("xai-graph", "style"),
                          Output("xai-cap", "children"), Output("xai-foot", "children"),
                          Output("xai-info", "children"), Output("shapv-box", "style"), Output("dep-box", "style"),
                          Input("st-cen", "data"), Input("xai", "value"), Input("shapv", "value"), Input("dep-f", "value"), Input("modelo", "data"),
                          State("pid", "value"))(self.explica)
        self.app.callback(Output("perf", "children"), Input("modelo", "data"), Input("perf-view", "value"))(self.desempenho)

    # ---------------------------------------------------------------- explicação
    def opcoes_metodo(self, m, atual):
        if self.s.registro.instancia(m).mostra_arvore:
            return [{"label": "Árvore de decisão", "value": "tree"}], "tree", "Visualização"
        return self.METODOS, (atual if atual in ("shap", "lime") else "shap"), "Método"

    def _fatores(self, m, cenario):
        positivos, negativos = self.s.shap.fatores(m, cenario)
        maximo = max([abs(e) for _, _, e in positivos + negativos] or [1])

        def itens(lista, classe):
            return [html.Div([
                html.Div([html.B(nome), html.Span(f" {valor}", className="factor-value")], className="factor-name"),
                html.Div([
                    html.Div([html.Div(className="factor-track"),
                              html.Div(className=f"factor-fill {classe}", style={"width": f"{max(18, 100 * abs(efeito) / maximo)}%"})], className="factor-bar"),
                    html.Span("↑ aumenta" if classe == "positive" else "↓ reduz", className=f"factor-direction {classe}"),
                ], className="factor-bar-row"),
            ], className="factor-item") for nome, valor, efeito in lista]

        coluna = lambda titulo, lista, classe: html.Div([html.Span(titulo, className="factor-heading"), html.Div(itens(lista, classe), className="factor-list")],
                                                        className="factor-column")
        return html.Div([coluna("Aumentam o risco", positivos, "positive"), coluna("Reduzem o risco", negativos, "negative")], className="factor-grid")

    @staticmethod
    def _texto(t):
        """Explicação de um gráfico de XAI, sempre começando com "Como interpretar:" em negrito."""
        partes = list(t) if isinstance(t, list) else [t]
        primeira = partes[0].split(" ", 1)[0] if partes and isinstance(partes[0], str) else ""
        if primeira and not (len(primeira) > 1 and primeira.isupper()):  # siglas como SHAP ficam como estão
            partes[0] = partes[0][0].lower() + partes[0][1:]  # depois dos dois-pontos, minúscula ("o gráfico…")
        return html.P([html.B("Como interpretar: "), *partes], className="explanation xai-interpretation")

    @staticmethod
    def _como_imagem(src, classe="xai-img"):
        """Saídas do gráfico quando ele é uma imagem PNG (o gráfico Plotly fica escondido)."""
        return src, classe, {}, no_update, ESCONDE

    @staticmethod
    def _como_grafico(figura):
        """Saídas do gráfico quando ele é Plotly (a imagem fica escondida).

        A altura vai explícita no contêiner: com config responsive e sem altura, o div colapsa
        e o SVG do Plotly transborda por cima do conteúdo de baixo."""
        return no_update, no_update, ESCONDE, figura, {"height": f"{figura.layout.height or 300}px"}

    def explica(self, v, metodo, vis, dep, m, pid):
        if not v or m not in self.s.registro.NOMES:
            return (no_update,) * 10
        shap, info = self.s.shap, self.c.info
        cenario = tuple(sorted((k, float(x)) for k, x in v.items()))
        raiz = m
        m = self.s.registro.chave_paciente(m, self.s.repo.paciente_ou_primeiro(pid)["pid"])  # o mesmo modelo do risco mostrado
        if self.s.registro.instancia(m).mostra_arvore:
            png, r = shap.arvore(m, cenario)
            final = self.s.registro.prever(m, dict(cenario))
            foot = html.Div([
                html.Div([
                    html.Div([html.Span("Resultado desta Árvore", className="factor-heading"),
                              html.B(fmt.pct(r["p_folha"], 0), className="tree-v"), html.Small("com doença na folha em que o paciente terminou")], className="tree-res"),
                    html.Div([html.Span(f"Resultado Final do {self.s.registro.nome(m)}", className="factor-heading"),
                              html.B(fmt.pct(final, 1), className="tree-v"), html.Small("média das 300 árvores (é o risco previsto acima)")], className="tree-res final"),
                ], className="tree-sum"),
                html.P("Caminho do paciente nesta árvore:", className="explanation"),
                html.Ol([html.Li(p) for p in r["passos"]], className="tree-path"),
                self._texto(["Cada caixa faz uma pergunta. Se a resposta for sim, o paciente segue para a esquerda; se for não, para a direita. "
                            "O caminho dele está em destaque, até a folha final, que mostra quantos pacientes de treino daquela folha tinham doença. "
                            "Esta é só uma das 300 árvores: cada uma vê os dados de um jeito, e o risco final é a média de todas. Por isso o resultado desta árvore pode ser bem diferente do final."]),
            ])
            return (*self._como_imagem(png, "xai-img tree"), "", foot, info("arvore"), ESCONDE, ESCONDE)
        if metodo == "lime":
            r = self.s.lime.explicar(m, cenario)
            foot = [f"Cada regra descreve uma condição encontrada para este paciente. Barras verdes aumentam a probabilidade de doença. Barras vermelhas reduzem essa estimativa. {r.texto}"]
            return (*self._como_imagem(r.png), "", self._texto(foot), info("lime"), ESCONDE, ESCONDE)
        if vis == "force":
            texto = shap.interpretacao(m, cenario, "force")
            foot = [self._fatores(m, cenario), self._texto(f"O gráfico mostra como as características do paciente alteraram a previsão em relação ao valor médio. {texto}")]
            return (*self._como_grafico(shap.force(m, cenario)), "", foot, info("force"), {}, ESCONDE)
        if vis == "dep":
            texto = shap.interpretacao(m, cenario, "dep", dep)
            foot = self._texto("Cada ponto representa um paciente da base. O eixo horizontal mostra o valor da variável escolhida. O eixo vertical mostra quanto ela alterou a previsão em relação à média. "
                               f"A cor representa outra variável que interage com ela. {texto} Tendências ascendentes indicam associação com maior contribuição ao risco. Não confirmam relação causal.")
            return (*self._como_imagem(shap.dependence(raiz, dep)), "", foot, info("dep"), {}, {})
        texto = shap.interpretacao(m, cenario, "summary")
        foot = [self._fatores(m, cenario),
                self._texto(f"O gráfico mostra como as características do paciente influenciam a previsão. À direita estão as características que aumentaram o risco. À esquerda, as que reduziram. {texto}")]
        return (*self._como_imagem(shap.summary(raiz)), "", foot, info("summary"), {}, ESCONDE)

    # ---------------------------------------------------------------- desempenho
    def desempenho(self, m, vis):
        reg, c, F = self.s.registro, self.c, self.s.figuras
        m = reg.valida(m)
        r = reg.metricas(m)
        k = r["conf"]
        conf = [{"real": "Com doença", "previsto": "Com doença", "n": k["vp"]}, {"real": "Com doença", "previsto": "Sem doença", "n": k["fn"]},
                {"real": "Sem doença", "previsto": "Com doença", "n": k["fp"]}, {"real": "Sem doença", "previsto": "Sem doença", "n": k["vn"]}]

        def painel(titulo, chave, grafico, texto):
            """Gráfico à esquerda; à direita, a definição (o texto do antigo (i)), uma linha e a explicação deste modelo."""
            definicao = INFO[chave][1]
            definicao = definicao() if callable(definicao) else definicao
            lado = html.Div([html.P([html.B(f"{titulo}: "), definicao], className="performance-explanation perf-def"),
                             html.Hr(className="perf-sep"),
                             html.P(texto, className="performance-explanation")], className="perf-lado")
            return html.Div([grafico, lado], className="performance-chart-layout")

        vis = vis if vis in ("roc", "calib", "matriz") else "roc"
        if vis == "calib":
            view = painel("Calibração", "calib", dcc.Graph(figure=F.calibracao(r["p"], r["y"]), config=F.CFG, className="performance-plot"),
                          ["Cada ponto agrupa pacientes com riscos previstos semelhantes. ",
                           "No eixo horizontal está o risco médio previsto pelo modelo. No eixo vertical está a proporção real de doença naquele grupo. ",
                           "Pontos próximos da linha diagonal indicam boa calibração. Desvios acima da linha sugerem subestimação. Desvios abaixo sugerem superestimação."])
        elif vis == "matriz":
            view = painel("Matriz de Confusão", "matriz",
                          html.Div([html.P("Corte em 50%", className="tiny"), c.matriz_confusao(conf, ("Sem doença", "Com doença"))], className="performance-matrix-plot"),
                          ["VP identifica corretamente quem tem doença. FN deixa de identificar um doente. FP gera um alerta em quem não tem doença. VN identifica corretamente a ausência. ",
                           "O corte em 50% é uma escolha didática. Cortes menores podem encontrar mais casos, mas gerar mais falsos positivos."])
        else:
            view = painel("Curva ROC", "roc", dcc.Graph(figure=F.roc([(reg.nome(m), r["roc"], r["auc"])]), config=F.CFG, className="performance-plot"),
                          ["A curva mostra se o modelo atribui riscos maiores aos pacientes que realmente têm doença. ",
                           f"A AUC deste modelo é {fmt.pct(100 * r['auc'], 1)}. ",
                           "Quanto mais próxima do canto superior esquerdo, melhor a separação. A AUC não representa a probabilidade clínica individual e depende da base utilizada."])

        return view
