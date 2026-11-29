"""Exames de imagem: previsão, visualização Grad-CAM e lista das radiografias."""
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from hev.callbacks.base import GrupoCallbacks
from hev.dominio.formatacao import FaixaRisco
from hev.dominio.formatacao import Formatador as fmt
from hev.ui.componentes import Componentes
from hev.ui.figuras import AZUL, VERM


class CallbacksImagem(GrupoCallbacks):

    CABECALHO = ["Imagem", "Probabilidade ↓", "ID", "Fonte", "Rótulo da base", "Previsão", "Onde o modelo olhou"]

    def registrar(self):
        app = self.app
        app.callback(Output("st-iid", "data", allow_duplicate=True), Input("iid", "value"), prevent_initial_call=True)(self.guarda_iid)
        app.callback(Output("tb-desc", "children"), Output("tb-dx", "children"), Output("tb-hint", "children"), Output("tb-vis", "children"), Output("tb-side", "children"),
                     Input("iid", "value"), Input("imode", "value"))(self.mostra)
        app.clientside_callback("function(v){return {opacity: v};}", Output("ov", "style"), Input("op", "value"), prevent_initial_call=True)
        app.callback(Output("st-tband", "data"), Input({"t": "tband", "k": ALL}, "n_clicks"), State("st-tband", "data"), prevent_initial_call=True)(self.filtra_faixa)
        app.callback(Output("tbands", "children"), Output("tab-rx", "children"), Input("st-tband", "data"), Input("tab-rx", "id"))(self.lista)
        app.callback(Output("st-iid", "data", allow_duplicate=True), Output("perfil", "value", allow_duplicate=True), Output("url", "pathname", allow_duplicate=True),
                     Input({"t": "row-iid", "iid": ALL}, "n_clicks"), Input("strip", "clickData"), prevent_initial_call=True)(self.abre_radiografia)

    def guarda_iid(self, iid):
        return iid or no_update

    @staticmethod
    def _acertou(r):
        return (r["p_tb"] >= 0.5) == (int(r["target"]) == 1)

    def mostra(self, iid, modo):
        c, repo = self.c, self.s.repo
        r = repo.imagem(iid)
        p = r["p_tb"] * 100
        tb, externa = p >= 50, r["fonte"].startswith("Montgomery")
        desc = r["fonte"] + (f" · {'masculino' if r.get('sex') == 'M' else 'feminino'}" if r.get("sex") else "") + (f" · {r['age']} anos" if r.get("age") else "")
        dx = [html.Div([html.P("Achado sugerido pelo modelo", className="eyebrow"), html.Div("Tuberculose" if tb else "Sem achados", className="v"),
                        c.chip(p, "Sugere tuberculose" if tb else "Sem alteração")]),
              html.Div([html.Div([html.P("Probabilidade de tuberculose", className="eyebrow"), c.info("probs")], className="hrow"),
                        html.Div(fmt.pct(p, 1), className="v num"), html.P("corte em 50%", className="sm muted")]),
              html.Div([html.P("Rótulo da base", className="eyebrow"), html.Div(r["label"], className="v v-sm"),
                        c.chip(0, "A previsão coincide", "b-baixo") if self._acertou(r) else c.chip(0, "A previsão não coincide", "b-alto")]),
              html.Div([html.Div([html.P("Fonte", className="eyebrow"), c.info("fonte")], className="hrow"), html.Div(repo.fonte_curta(r), className="v v-sm"),
                        html.Span("externa ao treino" if externa else "mesma origem do treino", className="chip " + ("b-mod" if externa else "b-info"))])]
        dica = ["O Grad-CAM mostra ", html.B("onde"), " a rede olhou para decidir sobre tuberculose. Aqui a atenção se concentrou no ", html.B(r["foco"]), "."]
        if externa:
            dica.append(" Esta imagem é de fonte externa: compare o mapa com o laudo ao lado.")
        return desc, dx, dica, self._visualizacao(r, modo), self._painel_lateral(r, p)

    @staticmethod
    def _visualizacao(r, modo):
        amp = Componentes.ampliavel  # radiografia com a lupa de ampliar no canto
        if modo == "side":
            return html.Div([html.Figure([amp(html.Img(src=r["img"], alt="Radiografia original"), classe="cxr"), html.Figcaption("Original")]),
                             html.Figure([amp(html.Img(src=r["cam"], alt="Mapa Grad-CAM"), classe="cxr"), html.Figcaption("Grad-CAM")])], className="cxr2")
        if modo == "orig":
            return amp(html.Img(src=r["img"], alt="Radiografia original"), classe="cxr")
        return html.Div([amp(html.Img(src=r["img"], alt="Radiografia"), html.Img(src=r["cam"], id="ov", alt="Mapa Grad-CAM sobreposto", style={"opacity": 0.85}), classe="cxr"),
                         html.Label("Opacidade do mapa", className="sm", htmlFor="op"),
                         dcc.Slider(id="op", min=0, max=1, step=0.05, value=0.85, marks=None, updatemode="drag")])

    def _painel_lateral(self, r, p):
        barra = lambda rot, w, cor: [html.Span(rot), html.Span(html.Span(style={"width": f"{w}%", "background": cor}), className="tr"), html.Span(fmt.pct(w, 1), className="v")]
        laudo = ([html.P(f"“{r['laudo']}”", className="laudo"), html.P("Texto original da base Montgomery, em inglês.", className="tiny")] if r.get("laudo")
                 else [html.P("A fonte Rahman não traz laudo, só o rótulo da imagem.", className="sm muted")])
        arquivo = html.A(r["arquivo"], href=r["source_url"], target="_blank") if r.get("source_url") else r["arquivo"]
        return [html.Div([html.P("Probabilidades", className="eyebrow"), self.c.info("probs")], className="hrow"),
                html.Div(barra("Tuberculose", p, VERM) + barra("Sem achados", 100 - p, AZUL), className="hb"),
                html.P("Laudo do Radiologista", className="eyebrow mt"), *laudo,
                html.P("Metadados e Rastreabilidade", className="eyebrow mt"),
                self.c.descricao([("Imagem", r["iid"]), ("Arquivo", arquivo),
                                  ("Sexo", {"M": "Masculino", "F": "Feminino"}.get(r.get("sex"), "Não informado")),
                                  ("Idade", f"{r['age']} anos" if r.get("age") else "Não informada"),
                                  ("Modelo", "JRLR22/rt26 · DenseNet121"), ("Entrada", "224×224, normalização ImageNet")])]

    def filtra_faixa(self, _, atual):
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update
        k = ctx.triggered_id["k"]
        return None if atual == k else k

    def lista(self, faixa, _):
        repo, c = self.s.repo, self.c
        imagens = sorted(repo.imagens(), key=lambda r: -r["p_tb"])
        L = [r for r in imagens if not faixa or FaixaRisco.de(r["p_tb"] * 100).k == faixa]
        linhas = [html.Tr([html.Td(html.Img(src=r["img"], className="thumb", alt="")), html.Td(c.chip(r["p_tb"] * 100, fmt.pct(r["p_tb"] * 100, 1))), html.Td(html.B(r["iid"])),
                           html.Td(repo.fonte_curta(r)), html.Td(r["label"]), html.Td("✓ coincide" if self._acertou(r) else "✗ não coincide"),
                           html.Td(r["foco"], className="sm")], id={"t": "row-iid", "iid": r["iid"]}, n_clicks=0, className="clk") for r in L]
        tabela = html.Table([html.Thead(html.Tr([html.Th(x) for x in self.CABECALHO])), html.Tbody(linhas)])
        bandas = c.bandas([r["p_tb"] * 100 for r in imagens], faixa, "tband", [("alto", "Alerta"), ("mod", "Intermediário"), ("baixo", "Baixa probabilidade")], "das radiografias")
        return bandas, tabela

    def abre_radiografia(self, _, clique):
        if ctx.triggered_id == "strip":
            if not clique:
                return no_update, no_update, no_update
            return clique["points"][0]["customdata"][0], "assist", "/imagem"
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update, no_update, no_update
        return ctx.triggered_id["iid"], "assist", "/imagem"
