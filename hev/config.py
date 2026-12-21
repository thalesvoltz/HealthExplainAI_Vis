"""Configuração da aplicação, lida das variáveis de ambiente."""
import os
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Configuracao:
    """Caminhos e opções do servidor. Use `Configuracao.do_ambiente()` para ler HOST, PORT, DEBUG e AQUECER."""

    raiz: Path = RAIZ
    host: str = "127.0.0.1"
    porta: int = 8050
    debug: bool = False
    aquecer: bool = True

    @property
    def dir_dados(self) -> Path:
        return self.raiz / "data"

    @property
    def dir_cache(self) -> Path:
        return self.dir_dados / "shap_cache"

    @property
    def dir_cache_modelos(self) -> Path:
        return self.dir_dados / "model_cache"

    @property
    def dir_assets(self) -> Path:
        return self.raiz / "assets"

    @property
    def arquivo_onnx(self) -> Path:
        return self.raiz / "models" / "saiyko_model.onnx"

    @staticmethod
    def carregar_env(arquivo=RAIZ / ".env"):
        """Lê o arquivo .env (CHAVE=valor por linha), se existir, sem sobrescrever o que já está no ambiente.
        Serve para guardar a chave do assistente na máquina sem digitá-la a cada vez (o .env não vai para o GitHub)."""
        try:
            linhas = Path(arquivo).read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for linha in linhas:
            linha = linha.strip()
            if linha and not linha.startswith("#") and "=" in linha:
                chave, valor = linha.split("=", 1)
                os.environ.setdefault(chave.strip(), valor.strip().strip('"').strip("'"))

    @classmethod
    def do_ambiente(cls) -> "Configuracao":
        cls.carregar_env()
        return cls(
            host=os.environ.get("HOST", "127.0.0.1"),
            porta=int(os.environ.get("PORT", 8050)),
            # Ligado por padrão no `python main.py`: o servidor reinicia ao salvar um .py e a página se atualiza sozinha.
            # Não afeta a produção (o gunicorn usa `main:server` e não chama `iniciar()`). DEBUG=0 desliga.
            debug=os.environ.get("DEBUG", "1") == "1",
            aquecer=os.environ.get("AQUECER", "1") != "0",
        )
