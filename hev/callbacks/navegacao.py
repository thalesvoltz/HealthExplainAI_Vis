"""Roteamento entre páginas e escolha do modelo guardada na sessão."""
from dash import Input, Output, State, no_update

from hev.callbacks.base import GrupoCallbacks
from hev.ui.paginas.calibragem import PaginaCalibragem
from hev.ui.paginas.cardio import PaginaCardio
from hev.ui.paginas.cardio_gestao import PaginaCardioGestao
from hev.ui.paginas.imagem import PaginaImagem, PaginaImagemGestao
from hev.ui.paginas.metadados import PaginaMetadados
from hev.ui.textos import POPUP, ROTAS, TITULOS


class CallbacksNavegacao(GrupoCallbacks):

    def __init__(self, app, servicos):
        super().__init__(app, servicos)
        self.cardio = PaginaCardio(servicos)
        self.cardio_gestao = PaginaCardioGestao(servicos)
        self.imagem = PaginaImagem(servicos)
        self.imagem_gestao = PaginaImagemGestao(servicos)
        self.metadados = PaginaMetadados(servicos)
        self.calibragem = PaginaCalibragem(servicos)

    def registrar(self):
        self.app.callback(
            Output("content", "children"), Output("eyebrow", "children"), Output("vtitle", "children"), Output("ctrls", "style"),
            Output("nav-cardio", "className"), Output("nav-meta-cardio", "className"), Output("nav-calib-cardio", "className"),
            Output("nav-tb", "className"), Output("nav-meta-imagem", "className"),
            Input("url", "pathname"), Input("perfil", "value"), State("st-pid", "data"), State("st-iid", "data"), State("st-mod", "data"),
        )(self.rota)
        # O modelo só é escolhido na gestão; a visão assistencial lê a escolha guardada em st-mod.
        self.app.callback(Output("st-mod", "data"), Input("modelo-g", "value"), State("st-mod", "data"), prevent_initial_call=True)(self.guarda_modelo)
        # Evidência médica: abre o site numa janela ao lado, direto no navegador
        self.app.clientside_callback(POPUP % ("https://www.openevidence.com/", "openevidence"), Output("ext-oe", "title"), Input("ext-oe", "n_clicks"), prevent_initial_call=True)
        self.app.clientside_callback(POPUP % ("https://www.uptodate.com/", "uptodate"), Output("ext-utd", "title"), Input("ext-utd", "n_clicks"), prevent_initial_call=True)

    def rota(self, path, perfil, pid, iid, modelo):
        gestao = perfil == "gestao"
        modelo = self.s.registro.valida(modelo)
        view = ROTAS.get(path or "/", "cardio")
        if view == "meta_cardio":
            page = self.metadados.render(area="cardio")
        elif view == "calib_cardio":
            page = self.calibragem.render()
        elif view == "meta_imagem":
            page = self.metadados.render(area="imagem")
        elif view == "tb":
            page = self.imagem_gestao.render() if gestao else self.imagem.render(iid=iid)
        else:
            page = self.cardio_gestao.render(modelo=modelo) if gestao else self.cardio.render(pid=pid, modelo=modelo)
        eyebrow, titulo, titulo_gestao = TITULOS[view]
        titulo = titulo_gestao if gestao and titulo_gestao else titulo
        ativo = lambda cond, cls="nav-link": cls + (" active" if cond else "")
        return (page, eyebrow, titulo, ({"display": "none"} if view.startswith(("meta_", "calib_")) else {}),
                ativo(view in ("cardio", "meta_cardio", "calib_cardio")), ativo(view == "meta_cardio", "nav-link nav-sub-link"),
                ativo(view == "calib_cardio", "nav-link nav-sub-link"),
                ativo(view in ("tb", "meta_imagem")), ativo(view == "meta_imagem", "nav-link nav-sub-link"))

    def guarda_modelo(self, m, atual):
        return m if m in self.s.registro.NOMES and m != atual else no_update
