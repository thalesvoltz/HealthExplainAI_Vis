"""Exames de imagem (câncer de mama): previsão, explicações Grad-CAM, SHAP e LIME e lista das ultrassonografias de teste."""
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from hev.callbacks.base import GrupoCallbacks
from hev.dominio.formatacao import FaixaRisco
from hev.dominio.formatacao import Formatador as fmt
from hev.ui.componentes import Componentes
from hev.ui.textos import INFO


class CallbacksImagem(GrupoCallbacks):

    PAGINA = 25
    CABECALHO = ["Imagem", "Probabilidade ↓", "ID", "Rótulo da base", "Onde o modelo olhou (Grad-CAM)"]

    def registrar(self):
        app = self.app
        app.callback(Output("st-iid", "data", allow_duplicate=True), Input("iid", "value"), prevent_initial_call=True)(self.guarda_iid)
        app.callback(Output("tb-desc", "children"), Output("tb-dx", "children"), Output("tb-hint", "children"), Output("tb-vis", "children"),
                     Output("tb-scale", "children"), Output("tb-info", "children"),
                     Input("iid", "value"), Input("rx-metodo", "value"))(self.mostra)
        app.callback(Output("st-tband", "data"), Output("st-more-rx", "data"), Input({"t": "tband", "k": ALL}, "n_clicks"), State("st-tband", "data"),
                     prevent_initial_call=True)(self.filtra_faixa)
        app.callback(Output("st-more-rx", "data", allow_duplicate=True), Input("more-rx", "n_clicks"), State("st-more-rx", "data"),
                     prevent_initial_call=True)(self.mostrar_mais)
        app.callback(Output("tbands", "children"), Output("tab-rx", "children"), Output("n-rx", "children"), Output("more-rx", "children"), Output("more-rx-box", "style"),
                     Input("st-tband", "data"), Input("st-more-rx", "data"), Input("tab-rx", "id"))(self.lista)
        app.callback(Output("st-iid", "data", allow_duplicate=True), Output("perfil", "value", allow_duplicate=True), Output("url", "pathname", allow_duplicate=True),
                     Input({"t": "row-iid", "iid": ALL}, "n_clicks"), prevent_initial_call=True)(self.abre_imagem)
        app.callback(Output("rx-perf", "children"), Input("rx-perf-view", "value"))(self.desempenho)

    def guarda_iid(self, iid):
        return iid or no_update

    NOME_METODO = {"gradcam": "Grad-CAM", "shap": "SHAP", "lime": "LIME"}
    CHAVE_MAPA = {"gradcam": "cam", "shap": "shap", "lime": "lime"}
    INFO_METODO = {"gradcam": "gradcam", "shap": "shap_rx", "lime": "lime_rx"}

    def mostra(self, iid, metodo):
        c, repo = self.c, self.s.repo
        r = repo.imagem(iid)
        metodo = metodo if metodo in self.NOME_METODO else "gradcam"
        p = r["p"] * 100
        mal = p >= 50
        desc = [html.P([html.Span("Exame: ", className="detail-label"), "ultrassonografia de mama"]),
                html.P([html.Span("Status da Lesão: ", className="detail-label"), html.B("Maligno" if mal else "Benigno")])]
        dx = html.Div(html.Div([html.Div([html.Span("Risco Previsto da Doença", className="eyebrow"), c.info("probs")], className="hrow"),
                                html.Div(fmt.pct(p, 1), className="big"),
                                c.chip(p, "Sugere lesão maligna", "b-alto") if mal else c.chip(p, "Sem sinal de malignidade", "b-baixo")],
                               className="risk-item"), className="risk-pair")
        return (desc, dx, self._interpreta(r, metodo, mal), self._visualizacao(r, metodo),
                self._escala(metodo), c.info(self.INFO_METODO[metodo]))

    @staticmethod
    def _interpreta(r, metodo, mal):
        classe = "maligna" if mal else "benigna ou normal"
        na = lambda foco: "na " + foco
        fim = " Mostra o que pesou para o modelo."
        if metodo == "shap":
            txt = [html.B("Como interpretar: "), "à esquerda está a imagem e à direita o mapa SHAP da probabilidade de maligno. O SHAP desfoca partes da imagem "
                   "e mede quanto a previsão muda. Vermelho empurra a previsão para maligno e azul, para benigno. Quanto mais forte a cor, maior o efeito."]
            if r.get("foco_shap"):
                txt += [" A área que mais empurra para maligno fica ", html.B(na(r["foco_shap"])), "."]
            return txt + [fim]
        if metodo == "lime":
            txt = [html.B("Como interpretar: "), f"a imagem foi dividida em {r['n_seg']} regiões (superpixels). O LIME apaga combinações delas e ajusta um modelo simples "
                   f"para descobrir quais mais pesam na decisão do modelo, que classificou esta imagem como {classe}. Das 5 regiões de maior peso, "
                   f"{r['n_lime']} {'apoia' if r['n_lime'] == 1 else 'apoiam'} essa decisão (verde) e "
                   f"{r['n_lime_contra']} {'a contraria' if r['n_lime_contra'] == 1 else 'a contrariam'} (vermelho)."]
            if r.get("foco_lime"):
                txt += [" A que apoia fica " if r["n_lime"] == 1 else " As que apoiam se concentram ", html.B(na(r["foco_lime"])), "."]
            return txt + [fim]
        txt = [html.B("Como interpretar: "), f"o modelo classificou esta imagem como {classe}. As cores quentes (vermelho e amarelo) marcam as áreas "
               "que mais pesaram para essa decisão, e as frias (azul), as que pouco pesaram."]
        if r.get("foco"):
            txt += [" Nesta imagem, a atenção se concentrou ", html.B(na(r["foco"])), "."]
        return txt + [" O mapa mostra onde o modelo olhou."]

    @staticmethod
    def _escala(metodo):
        if metodo == "shap":
            return None  # a figura do shap.image_plot já traz a barra de cores
        if metodo == "lime":
            return html.Div([html.I(className="lime-sim"), html.Span("apoia a decisão do modelo"), html.I(className="lime-nao"), html.Span("contraria a decisão")],
                            className="scale scale-lime")
        return html.Div([html.Span("baixa relevância"), html.I(), html.Span("alta relevância")], className="scale")

    def _visualizacao(self, r, metodo):
        """Figuras geradas pelas próprias bibliotecas (pytorch-grad-cam, shap.image_plot e LIME com mark_boundaries)."""
        amp = Componentes.ampliavel  # imagem com a lupa de ampliar no canto
        mapa, nome = r[self.CHAVE_MAPA[metodo]], self.NOME_METODO[metodo]
        if metodo == "shap":  # o image_plot já mostra a imagem original ao lado do mapa
            return amp(html.Img(src=mapa, alt="Figura SHAP (shap.image_plot)"), classe="shap-fig rx-zoom")
        # Uma lupa só, fora das imagens, que amplia as duas lado a lado.
        return amp(html.Div([html.Figure([html.Div(html.Img(src=r["img"], alt="Imagem original"), className="cxr"), html.Figcaption("Original")]),
                             html.Figure([html.Div(html.Img(src=mapa, alt=f"Mapa {nome}"), className="cxr"), html.Figcaption(nome)])], className="cxr2"),
                   classe="rx-zoom zoom-lado")

    def desempenho(self, vis):
        """Curva ROC ou matriz de confusão nas imagens de teste, com a definição e a leitura ao lado."""
        repo, c, F = self.s.repo, self.c, self.s.figuras

        def painel(titulo, chave, grafico, texto):
            lado = html.Div([html.P([html.B(f"{titulo}: "), INFO[chave][1]], className="performance-explanation perf-def"),
                             html.Hr(className="perf-sep"), html.P(texto, className="performance-explanation")], className="perf-lado")
            return html.Div([grafico, lado], className="performance-chart-layout")

        m = repo.metricas_rx()
        if vis == "matriz":
            linhas = repo.confusao_rx()
            n = lambda real, prev: next(x["n"] for x in linhas if x["real"] == real and x["previsto"] == prev)
            neg, pos = repo.ROTULOS_RX
            fp, fn = n(neg, pos), n(pos, neg)
            return painel("Matriz de Confusão", "matriz_rx", c.matriz_confusao(linhas, repo.ROTULOS_RX),
                          f"Nas {m['n']} imagens de teste, com o corte de 50%, o modelo acerta {fmt.pct(100 * m['acc'])}. "
                          f"Ele deixa passar {fn} lesões malignas (FN) e aponta maligno em {fp} imagens benignas ou normais (FP).")
        curva = [("DenseNet121 · teste", repo.roc_rx(), m["auc"])]
        return painel("Curva ROC", "roc_rx", dcc.Graph(figure=F.roc(curva), config=F.CFG, className="performance-plot"),
                      f"A AUC é {fmt.pct(100 * m['auc'], 1)} nas {m['n']} imagens de teste. "
                      "Quanto mais a curva se aproxima do canto superior esquerdo, melhor o modelo separa lesões malignas das benignas ou normais.")

    def filtra_faixa(self, _, atual):
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update, no_update
        k = ctx.triggered_id["k"]
        return (None if atual == k else k), self.PAGINA

    def mostrar_mais(self, cliques, n):
        return (n or self.PAGINA) + self.PAGINA if cliques else no_update

    def lista(self, faixa, quantos, _):
        repo, c = self.s.repo, self.c
        quantos = quantos or self.PAGINA
        imagens = sorted(repo.imagens(), key=lambda r: -r["p"])
        L = [r for r in imagens if not faixa or FaixaRisco.de(r["p"] * 100).k == faixa]
        linhas = [html.Tr([html.Td(html.Img(src=r["img"], className="thumb", alt="")), html.Td(c.chip(r["p"] * 100, fmt.pct(r["p"] * 100, 1))), html.Td(html.B(r["iid"])),
                           html.Td(r["label"]),
                           html.Td(r["foco"], className="sm")], id={"t": "row-iid", "iid": r["iid"]}, n_clicks=0, className="clk") for r in L[:quantos]]
        tabela = html.Table([html.Thead(html.Tr([html.Th(x) for x in self.CABECALHO])), html.Tbody(linhas)])
        bandas = c.bandas([r["p"] * 100 for r in imagens], faixa, "tband", [("alto", "Alto risco"), ("mod", "Risco moderado"), ("baixo", "Baixo risco")], "das imagens")
        resto = len(L) - quantos
        return (bandas, tabela, f"{len(L)} imagem(ns)", f"Mostrar mais {min(self.PAGINA, resto)} de {resto}",
                ({"justifyContent": "center"} if resto > 0 else {"display": "none"}))

    def abre_imagem(self, _):
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update, no_update, no_update
        return ctx.triggered_id["iid"], "assist", "/imagem"
