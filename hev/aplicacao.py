"""Aplicação Dash: junta configuração, serviços, layout e callbacks."""
import threading

from dash import Dash

from hev.callbacks.cardio import CallbacksCardio
from hev.callbacks.chat import CallbacksChat
from hev.callbacks.explicacao import CallbacksExplicacao
from hev.callbacks.gestao import CallbacksGestao
from hev.callbacks.imagem import CallbacksImagem
from hev.callbacks.metadados import CallbacksMetadados
from hev.callbacks.navegacao import CallbacksNavegacao
from hev.config import Configuracao
from hev.servicos import Servicos
from hev.ui.layout import LayoutPrincipal


class HealthExplainApp:
    """Cria o app Dash e expõe `server` (WSGI, para o gunicorn) e `iniciar()` (servidor local)."""

    TITULO = "HealthExplainAI Vis"
    FONTES = ["https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap"]
    GRUPOS_CALLBACKS = (CallbacksNavegacao, CallbacksCardio, CallbacksExplicacao, CallbacksGestao,
                        CallbacksImagem, CallbacksMetadados, CallbacksChat)

    def __init__(self, config: Configuracao | None = None):
        self.config = config or Configuracao.do_ambiente()
        self.servicos = Servicos.criar(self.config)
        self.app = Dash(__name__, title=self.TITULO, suppress_callback_exceptions=True,
                        assets_folder=str(self.config.dir_assets), external_stylesheets=self.FONTES)
        self.app.layout = LayoutPrincipal(self.servicos.componentes, self.servicos.registro.PADRAO).montar()
        for grupo in self.GRUPOS_CALLBACKS:
            grupo(self.app, self.servicos).registrar()
        self._aquecimento = None
        if self.config.aquecer:
            self.aquecer_em_segundo_plano()

    @property
    def server(self):
        return self.app.server

    def aquecer_em_segundo_plano(self):
        """Treina os modelos e pré-calcula o SHAP sem bloquear a subida do servidor."""
        if self._aquecimento is None:
            self._aquecimento = threading.Thread(target=self.servicos.aquecer, name="aquecimento", daemon=True)
            self._aquecimento.start()

    def iniciar(self):
        # 127.0.0.1 e não "localhost": no Windows, localhost tenta IPv6 primeiro e cada conexão fica mais lenta.
        # 0.0.0.0 não abre no navegador; serve só para aceitar conexões de outras máquinas.
        host = "127.0.0.1" if self.config.host in ("0.0.0.0", "localhost") else self.config.host
        print(f"\n  HealthExplainAI Vis: abra http://{host}:{self.config.porta}\n")
        self.app.run(host=self.config.host, port=self.config.porta, debug=self.config.debug, threaded=True)
