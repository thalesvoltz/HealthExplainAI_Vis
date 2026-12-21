"""Aplicação Dash: junta configuração, serviços, layout e callbacks."""
import importlib.util
import os
import pkgutil
import threading

from dash import Dash

from hev.callbacks.calibragem import CallbacksCalibragem
from hev.callbacks.cardio import CallbacksCardio
from hev.callbacks.chat import CallbacksChat
from hev.callbacks.explicacao import CallbacksExplicacao
from hev.callbacks.gestao import CallbacksGestao
from hev.callbacks.imagem import CallbacksImagem
from hev.callbacks.navegacao import CallbacksNavegacao
from hev.config import Configuracao
from hev.servicos import Servicos
from hev.ui.layout import LayoutPrincipal


class HealthExplainApp:
    """Cria o app Dash e expõe `server` (WSGI, para o gunicorn) e `iniciar()` (servidor local)."""

    TITULO = "HealthExplainAI Vis"
    FONTES = ["https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap"]
    GRUPOS_CALLBACKS = (CallbacksNavegacao, CallbacksCardio, CallbacksExplicacao, CallbacksGestao,
                        CallbacksImagem, CallbacksChat, CallbacksCalibragem)

    def __init__(self, config: Configuracao | None = None):
        self.config = config or Configuracao.do_ambiente()
        self.servicos = Servicos.criar(self.config)
        self.app = Dash(__name__, title=self.TITULO, suppress_callback_exceptions=True,
                        assets_folder=str(self.config.dir_assets), external_stylesheets=self.FONTES)
        self.app.layout = LayoutPrincipal(self.servicos.componentes, self.servicos.registro.PADRAO).montar()
        for grupo in self.GRUPOS_CALLBACKS:
            grupo(self.app, self.servicos).registrar()
        self._aquecimento = None
        if self.config.aquecer and not self._processo_vigia():
            self.aquecer_em_segundo_plano()

    def _processo_vigia(self):
        """Com o recarregamento automático, o Flask mantém um processo que só vigia os arquivos e reinicia o servidor;
        o servidor de verdade é o processo filho (WERKZEUG_RUN_MAIN=true). O vigia não precisa pré-calcular nada."""
        return self.config.debug and os.environ.get("WERKZEUG_RUN_MAIN") != "true"

    @property
    def server(self):
        return self.app.server

    def aquecer_em_segundo_plano(self):
        """Treina os modelos e pré-calcula o SHAP sem bloquear a subida do servidor."""
        if self._aquecimento is None:
            self._aquecimento = threading.Thread(target=self.servicos.aquecer, name="aquecimento", daemon=True)
            self._aquecimento.start()

    @staticmethod
    def _compat_python314():
        """O Dash 2.18 usa pkgutil.find_loader no recarregamento automático, e o Python 3.14 removeu essa função.
        Recoloca-a com o mesmo comportamento (o loader do módulo, ou None); sem isso o modo debug quebra ao iniciar."""
        if not hasattr(pkgutil, "find_loader"):
            def find_loader(nome):
                spec = importlib.util.find_spec(nome)
                return spec.loader if spec else None
            pkgutil.find_loader = find_loader

    def iniciar(self):
        # 127.0.0.1 e não "localhost": no Windows, localhost tenta IPv6 primeiro e cada conexão fica mais lenta.
        # 0.0.0.0 não abre no navegador; serve só para aceitar conexões de outras máquinas.
        host = "127.0.0.1" if self.config.host in ("0.0.0.0", "localhost") else self.config.host
        print(f"\n  HealthExplainAI Vis: abra http://{host}:{self.config.porta}\n")
        self._compat_python314()
        # debug: reinicia o servidor ao salvar um .py e atualiza a página aberta (hot reload; CSS de assets/ sem recarregar a página).
        # Sem a barra de ferramentas de depuração do Dash na tela; os erros aparecem no terminal.
        # max_retry: a página espera até ~3 min o servidor voltar (o padrão, 8 tentativas, dá só ~24 s).
        self.app.run(host=self.config.host, port=self.config.porta, debug=self.config.debug, threaded=True,
                     dev_tools_ui=False, dev_tools_props_check=False, dev_tools_hot_reload_max_retry=60)
