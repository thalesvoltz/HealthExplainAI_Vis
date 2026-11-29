"""Dados clínicos, visão assistencial: paciente, simulação what-if, risco e histórico."""
from dash import ALL, Input, Output, State, ctx, html, no_update

from hev.callbacks.base import GrupoCallbacks
from hev.dominio import variaveis as V
from hev.dominio.formatacao import Formatador as fmt


class CallbacksCardio(GrupoCallbacks):

    def registrar(self):
        app = self.app
        app.callback(Output("st-pid", "data"), Input("pid", "value"), prevent_initial_call=True)(self.guarda_pid)
        app.callback(Output({"t": "wn", "f": ALL}, "value"), Output({"t": "wc", "f": ALL}, "value"),
                     Input("pid", "value"), Input("wi-reset", "n_clicks"), prevent_initial_call=True)(self.restaura)
        app.callback(Output("pt-desc", "children"), Output("risk-box", "children"), Output("sim-chip", "children"),
                     Output({"t": "wl", "f": ALL}, "children"), Output({"t": "wl", "f": ALL}, "className"), Output({"t": "wp", "f": ALL}, "children"),
                     Output("st-wi", "data"), Output("st-cen", "data"), Output("wi-res", "children"),
                     Input({"t": "wn", "f": ALL}, "value"), Input({"t": "wc", "f": ALL}, "value"), Input("modelo", "data"), State("pid", "value"))(self.atualiza)
        app.callback(Output("st-hist", "data"), Input("save", "n_clicks"), State("st-cen", "data"), State("pid", "value"), State("st-hist", "data"),
                     State("modelo", "data"), prevent_initial_call=True)(self.salva)
        app.callback(Output("hist-box", "children"), Output("export", "style"), Input("st-hist", "data"), Input("whatif", "id"))(self.mostra_historico)
        app.callback(Output("dl", "data"), Input("export", "n_clicks"), State("st-hist", "data"), prevent_initial_call=True)(self.exporta)

    # ---------------------------------------------------------------- paciente e cenário
    def guarda_pid(self, pid):
        return pid or no_update

    def restaura(self, pid, _):
        p = self.s.repo.paciente_ou_primeiro(pid)
        return ([float(p[o["id"]["f"]]) for o in ctx.outputs_list[0]],
                [int(p[o["id"]["f"]]) for o in ctx.outputs_list[1]])

    def _cenario(self, pid, nums, cats):
        """Valores originais do paciente com as mudanças feitas nos controles."""
        p = self.s.repo.paciente_ou_primeiro(pid)
        v = self.s.repo.valores(p)
        for entradas, valores in zip(ctx.inputs_list[:2], (nums, cats)):
            for o, x in zip(entradas, valores):
                if x is not None:
                    v[o["id"]["f"]] = float(x)
        return p, v

    @staticmethod
    def _mudou(v, p, f):
        return abs(v[f] - float(p[f])) > 1e-9

    @staticmethod
    def _diferenca(r, r_original):
        d = round(r - r_original)
        if d == 0:
            return html.Span("sem mudança", className="risk-delta igual")
        return html.Span(f"{'▲ +' if d > 0 else '▼ −'}{abs(d)} {'ponto' if abs(d) == 1 else 'pontos'}", className="risk-delta " + ("sobe" if d > 0 else "desce"))

    def _bloco_risco(self, r, r_original, simulado):
        """Risco do paciente sempre fixo; com simulação, o risco do cenário aparece ao lado, com a diferença."""
        c = self.c

        def item(titulo, valor, extra=None, classe=""):
            return html.Div([html.Div([html.Span(titulo, className="eyebrow"), c.info("risco")], className="hrow"),
                             html.Div(fmt.pct(valor), className="big"), c.chip(valor), extra], className=f"risk-item {classe}".strip())

        itens = [item("Risco Previsto do Paciente", r_original)]
        if simulado:
            itens.append(item("Risco no Cenário Simulado", r, self._diferenca(r, r_original), "sim"))
        return html.Div(itens, className="risk-pair" + (" dupla" if simulado else ""))

    def _faixa_simulacao(self, r, r_original, simulado):
        """Resultado da simulação dentro do cartão do what-if, para ver o risco mudar sem subir a página."""
        if not simulado:
            return None  # sem simulação a faixa some (o risco do paciente já está no topo)
        return [html.Span("Risco Previsto do Paciente: "), html.B(fmt.pct(r_original)), html.Span("  →  Risco no Cenário Simulado: "),
                html.B(fmt.pct(r)), " ", self.c.chip(r), " ", self._diferenca(r, r_original)]

    def atualiza(self, nums, cats, m, pid):
        reg = self.s.registro
        m = reg.valida(m)
        p, v = self._cenario(pid, nums, cats)
        simulado = any(self._mudou(v, p, f) for f in V.FEATS)
        mp = reg.chave_paciente(m, p["pid"])  # modelo que não viu este paciente: o risco bate com a lista da gestão
        # Uma única chamada ao modelo: cenário atual + paciente original
        riscos = reg.prever_lote(mp, [v, self.s.repo.valores(p)])
        r, r_original = float(riscos[0]), float(riscos[1])
        desc = [
            html.P([html.Span("Idade: ", className="detail-label"), f"{fmt.nf(p['age'])} anos"]),
            html.P([html.Span("Sexo: ", className="detail-label"), V.CAT["sex"][int(p["sex"])]]),
            html.P([html.Span("Sintomas: ", className="detail-label"), V.CAT["cp"][int(p["cp"])].lower()]),
            html.P([html.Span("Desfecho na Angiografia: ", className="detail-label"), html.B("Com doença" if int(p["target"]) else "Sem doença")]),
        ]
        f_de = lambda o: o["id"]["f"]
        rotulos = [fmt.val(f_de(o), v[f_de(o)]) for o in ctx.outputs_list[3]]
        classes = ["chg" if self._mudou(v, p, f_de(o)) else "" for o in ctx.outputs_list[4]]
        originais = [f"paciente: {fmt.val(f_de(o), p[f_de(o)])}" + (f" · {V.REF[f_de(o)]}" if f_de(o) in V.REF else "") for o in ctx.outputs_list[5]]
        chip = html.Span("cenário simulado", className="chip b-mod") if simulado else None
        return desc, self._bloco_risco(r, r_original, simulado), chip, rotulos, classes, originais, (v if simulado else None), v, self._faixa_simulacao(r, r_original, simulado)

    # ---------------------------------------------------------------- histórico de cenários
    def salva(self, n, v, pid, historico, m):
        if not n:
            return no_update
        repo, reg = self.s.repo, self.s.registro
        p = repo.paciente_ou_primeiro(pid)
        v = v or repo.valores(p)
        mudancas = ", ".join(f"{V.NOME[f]}: {fmt.val(f, p[f])} → {fmt.val(f, v[f])}" for f in V.FEATS if self._mudou(v, p, f)) or "valores originais"
        historico = list(historico or [])
        return historico + [{"n": len(historico) + 1, "pid": p["pid"], "modelo": reg.nome(m), "mud": mudancas, "res": fmt.pct(reg.prever(reg.chave_paciente(m, p["pid"]), v), 1)}]

    def mostra_historico(self, historico, _):
        if not historico:
            return None, {"display": "none"}
        cab = ["#", "Paciente", "Modelo", "Mudanças", "Resultado"]
        linhas = [html.Tr([html.Td(h["n"]), html.Td(h["pid"]), html.Td(h.get("modelo", "")), html.Td(h["mud"]), html.Td(h.get("res", ""), className="n")]) for h in historico]
        return html.Div(html.Table([html.Thead(html.Tr([html.Th(x) for x in cab])), html.Tbody(linhas)]), className="tbl-w"), {}

    def exporta(self, n, historico):
        if not n or not historico:
            return no_update
        q = lambda s: '"' + str(s).replace('"', '""') + '"'
        linhas = ["n;paciente;modelo;mudancas;resultado"] + [f"{h['n']};{h['pid']};{q(h.get('modelo', ''))};{q(h['mud'])};{q(h.get('res', ''))}" for h in historico]
        return dict(content="﻿" + "\n".join(linhas), filename="cenarios_healthexplainai.csv")
