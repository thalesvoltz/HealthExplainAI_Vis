"""Assistente conversacional: contexto da tela, sugestões e histórico do chat."""
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from hev.assistente.agente import IndisponivelAgora, LimiteGratuito
from hev.callbacks.base import GrupoCallbacks
from hev.ui.textos import CHIPS, ROTAS


class CallbacksChat(GrupoCallbacks):

    def registrar(self):
        app = self.app
        app.callback(Output("chat-modal", "is_open"), Output("chips", "children"), Output("chat-ctx", "children"), Output("chat-off", "children"),
                     Input("open-chat", "n_clicks"), State("url", "pathname"), State("perfil", "value"), State("st-pid", "data"), State("st-iid", "data"),
                     State("st-wi", "data"), prevent_initial_call=True)(self.abre)
        app.callback(Output("st-chat", "data"), Output("q", "value"),
                     Input("send", "n_clicks"), Input({"t": "chip", "q": ALL}, "n_clicks"), Input("chat-new", "n_clicks"),
                     State("q", "value"), State("st-chat", "data"), State("url", "pathname"), State("perfil", "value"), State("st-pid", "data"),
                     State("st-iid", "data"), State("st-wi", "data"), State("st-mod", "data"), prevent_initial_call=True)(self.conversa)
        app.callback(Output("chat-log", "children"), Input("st-chat", "data"))(self.mostra)

    @staticmethod
    def _contexto(path, perfil, pid, iid, wi, modelo=None):
        return {"view": ROTAS.get(path or "/", "cardio"), "perfil": perfil, "pid": pid, "iid": iid, "wi": wi, "modelo": modelo}

    @staticmethod
    def _chave(c):
        if c["view"] in ("meta_cardio", "meta_imagem"):
            return c["view"]
        if c["view"] == "calib_cardio":
            return "gestao"
        if c["view"] == "tb":
            return "tbg" if c["perfil"] == "gestao" else "tb"
        return "gestao" if c["perfil"] == "gestao" else "cardio"

    def abre(self, _, path, perfil, pid, iid, wi):
        c = self._contexto(path, perfil, pid, iid, wi)
        chips = [html.Button(t, id={"t": "chip", "q": t}, n_clicks=0, type="button") for t in CHIPS[self._chave(c)](c)]
        rotulo = {"tb": f"Imagem {iid}", "meta_cardio": "Metadados de Dados clínicos", "meta_imagem": "Metadados de Exames de imagem",
                  "calib_cardio": "Calibragem do Modelo"}.get(
            c["view"], "Todos os pacientes" if perfil == "gestao" else f"Paciente {pid}{' · cenário simulado' if wi else ''}")
        aviso = None if self.s.assistente.disponivel() else self.s.assistente.aviso_configuracao()
        return True, chips, rotulo, aviso

    def conversa(self, _enviar, _chips, _novo, pergunta, historico, path, perfil, pid, iid, wi, modelo):
        gatilho = ctx.triggered_id
        if gatilho == "chat-new":
            return [], ""
        if isinstance(gatilho, dict):
            if not ctx.triggered[0]["value"]:
                return no_update, no_update
            pergunta = gatilho["q"]
        pergunta = (pergunta or "").strip()
        if not pergunta:
            return no_update, no_update
        historico = list(historico or [])
        if not self.s.assistente.disponivel():
            resposta = self.s.assistente.aviso_configuracao()
        else:
            try:
                resposta = self.s.assistente.perguntar(historico, pergunta, self._contexto(path, perfil, pid, iid, wi, modelo))
            except LimiteGratuito:
                resposta = "O limite gratuito de perguntas por minuto foi atingido. Aguarde um minuto e pergunte de novo."
            except IndisponivelAgora:
                resposta = "O serviço do assistente está sobrecarregado neste momento. Tente de novo em alguns instantes."
            except Exception as e:
                resposta = f"Não consegui responder agora ({type(e).__name__})."
            resposta = resposta.replace(" — ", ", ").replace("—", ",")
        return historico + [{"role": "user", "content": pergunta}, {"role": "assistant", "content": resposta}], ""

    def mostra(self, historico):
        if not historico:
            return html.P("Pergunte sobre o paciente ou a imagem na tela, sobre a população ou sobre o desempenho dos modelos.", className="empty")
        return [html.Div(html.Div(dcc.Markdown(m["content"]) if m["role"] == "assistant" else m["content"], className="bub"),
                         className="msg " + ("a" if m["role"] == "assistant" else "u")) for m in historico]
