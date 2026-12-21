"""Calibragem do modelo: escolha das variáveis (transfer list), validação, hiperparâmetros e retreino dos modelos."""
import threading

from dash import ALL, Input, Output, State, ctx, html, no_update

from hev.callbacks.base import GrupoCallbacks
from hev.dominio import variaveis as V
from hev.dominio.formatacao import Formatador as fmt
from hev.modelos.configuracao import ConfigTreino

HP = {"t": "hp", "m": ALL, "p": ALL}


class CallbacksCalibragem(GrupoCallbacks):

    # (chave da métrica, título da coluna, chave do texto de ajuda em INFO)
    METRICAS = [("acc", "Acurácia", "m_acc"), ("prec", "Precisão", "m_prec"), ("sens", "Recall", "m_sens"), ("f1", "F1 Score", "m_f1"),
                ("auc", "AUC-ROC", "m_auc")]

    def registrar(self):
        app = self.app
        app.callback(Output("cal-vars", "data"), Input("cal-add", "n_clicks"), Input("cal-add-all", "n_clicks"),
                     Input("cal-rem", "n_clicks"), Input("cal-rem-all", "n_clicks"),
                     State("cal-disp", "value"), State("cal-usa", "value"), State("cal-vars", "data"), prevent_initial_call=True)(self.transfere)
        app.callback(Output("cal-disp", "options"), Output("cal-disp", "value"), Output("cal-usa", "options"), Output("cal-usa", "value"),
                     Output("cal-n-disp", "children"), Output("cal-n-usa", "children"), Output("cal-vars-msg", "children"),
                     Input("cal-vars", "data"))(self.listas)
        app.callback(Output("cal-dobras-txt", "children"), Input("cal-dobras", "value"))(self.texto_dobras)
        app.callback(Output("cal-pend", "children"), Output("cal-aplicar", "disabled"),
                     Input("cal-vars", "data"), Input("cal-dobras", "value"), Input(HP, "value"), Input("cal-tabela", "children"))(self.pendente)
        app.callback(Output("cal-tabela", "children"), Output("cal-status", "children"),
                     Output("cal-vars", "data", allow_duplicate=True), Output("cal-dobras", "value"), Output(HP, "value"),
                     Input("cal-aplicar", "n_clicks"), Input("cal-padrao", "n_clicks"),
                     State("cal-vars", "data"), State("cal-dobras", "value"), State(HP, "value"),
                     prevent_initial_call="initial_duplicate")(self.aplica)

    # ---------------------------------------------------------------- transfer list
    def transfere(self, _a, _aa, _r, _ra, marcadas_disp, marcadas_usa, usadas):
        usadas = set(usadas or [])
        acao = ctx.triggered_id
        if acao == "cal-add":
            usadas |= set(marcadas_disp or [])
        elif acao == "cal-add-all":
            usadas = set(V.FEATS)
        elif acao == "cal-rem":
            usadas -= set(marcadas_usa or [])
        elif acao == "cal-rem-all":
            usadas = set()
        return [f for f in V.FEATS if f in usadas]

    def listas(self, usadas):
        usadas = [f for f in V.FEATS if f in set(usadas or [])]
        disponiveis = [f for f in V.FEATS if f not in usadas]
        opcoes = lambda fs: [{"label": html.Span([V.NOME[f], html.Small(f, className="tl-cod")]), "value": f} for f in fs]
        minimo = self.s.registro.MIN_VARIAVEIS
        msg = (html.Span(f"Escolha pelo menos {minimo} variáveis para treinar os modelos.", className="warn-t")
               if len(usadas) < minimo else None)
        return (opcoes(disponiveis), [], opcoes(usadas), [], f"{len(disponiveis)}", f"{len(usadas)} de {len(V.FEATS)}", msg)

    @staticmethod
    def texto_dobras(k):
        k = k if k in ConfigTreino.DOBRAS else 5
        treino, teste = ConfigTreino.proporcao(k)
        return f"Cada rodada: treino com {treino}% e teste com {teste}% dos pacientes, repetido {k} vezes."

    # ---------------------------------------------------------------- configuração
    def _config(self, usadas, dobras, controles, valores):
        """Monta a configuração a partir dos controles. `controles` é a lista do ctx com os ids dos hiperparâmetros."""
        reg = self.s.registro
        hiper = {c.chave: c.hiper_padrao() for c in reg.CLASSES}
        for i, valor in zip([o["id"] for o in controles], valores or []):
            specs = {h.param: h for h in reg.hiper_da_classe(i["m"])}
            if i["p"] in specs:
                hiper[i["m"]][i["p"]] = specs[i["p"]].valida(valor)
        return ConfigTreino.criar(usadas or [], dobras or 5, hiper)

    def pendente(self, usadas, dobras, valores, _tabela):
        reg = self.s.registro
        cfg = self._config(usadas, dobras, ctx.inputs_list[2], valores)
        if len(cfg.variaveis) < reg.MIN_VARIAVEIS:
            return html.Span("Faltam variáveis para treinar.", className="warn-t"), True
        if cfg == reg.config:
            texto = "Configuração aplicada: padrão." if not reg.personalizado else "Configuração aplicada: personalizada."
            return html.Span(texto, className="tiny"), True
        return html.Span("Há alterações ainda não aplicadas.", className="chip b-mod"), False

    def aplica(self, _aplicar, _padrao, usadas, dobras, valores):
        reg = self.s.registro
        acao = ctx.triggered_id
        sem_mudar_controles = (no_update, no_update, [no_update] * len(ctx.outputs_list[-1]))
        if acao not in ("cal-aplicar", "cal-padrao"):  # abertura da página: só mostra a tabela atual
            return (self._tabela(), None, *sem_mudar_controles)

        cfg = reg.config_padrao() if acao == "cal-padrao" else self._config(usadas, dobras, ctx.states_list[-1], valores)
        antes = {m: reg.metricas(m) for m in reg.NOMES}
        try:
            mudou = reg.aplicar(cfg)
        except ValueError as exc:
            return (self._tabela(), html.Span(str(exc), className="warn-t"), *sem_mudar_controles)
        status = None
        if mudou:
            # Treina os três já aqui (as métricas aparecem na tabela); o SHAP e o LIME são pré-calculados em segundo plano.
            for m in reg.NOMES:
                reg.metricas(m)
            threading.Thread(target=self.s.aquecer, name="aquecimento-calibragem", daemon=True).start()
            status = html.Span(["Modelos retreinados. ", html.B(reg.resumo_config()), ". Todos os painéis já usam a nova configuração."],
                               className="chip b-baixo cal-ok")
        else:
            status = html.Span("Nada mudou: os modelos já estavam com esta configuração.", className="tiny")

        if acao == "cal-padrao":
            hp = [reg.hiper_da_classe(o["id"]["m"]) for o in ctx.outputs_list[-1]]
            valores_padrao = [next(h.padrao for h in specs if h.param == o["id"]["p"]) for specs, o in zip(hp, ctx.outputs_list[-1])]
            controles = (list(cfg.variaveis), cfg.dobras, valores_padrao)
        else:
            controles = sem_mudar_controles
        return (self._tabela(antes if mudou else None), status, *controles)

    # ---------------------------------------------------------------- tabela de comparação
    def _tabela(self, antes=None):
        reg = self.s.registro
        atual = {m: reg.metricas(m) for m in reg.NOMES}

        def celula(m, k):
            v = 100 * atual[m][k]
            filhos = [fmt.pct(v, 1)]
            if antes:
                d = v - 100 * antes[m][k]
                if abs(d) >= 0.05:
                    filhos.append(html.Small(f" {'▲ +' if d > 0 else '▼ −'}{fmt.nf(abs(d), 1)}", className="cal-delta " + ("sobe" if d > 0 else "desce")))
            return html.Td(filhos, className="n")

        def nome(m):
            return html.Td(html.B(reg.nome(m)))

        cab = html.Tr([html.Th("Modelo")] + [html.Th(html.Span([t, " ", self.c.info(ajuda)], className="cal-th")) for _, t, ajuda in self.METRICAS])
        linhas = [html.Tr([nome(m)] + [celula(m, k) for k, _, _ in self.METRICAS]) for m in reg.NOMES]
        return html.Table([html.Thead(cab), html.Tbody(linhas)], className="cal-tab")
