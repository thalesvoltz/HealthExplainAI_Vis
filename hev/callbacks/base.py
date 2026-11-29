"""Classe base dos grupos de callbacks."""
from abc import ABC, abstractmethod


class GrupoCallbacks(ABC):
    """Cada grupo registra no app Dash os callbacks de uma área da interface."""

    def __init__(self, app, servicos):
        self.app = app
        self.s = servicos
        self.c = servicos.componentes

    @abstractmethod
    def registrar(self) -> None:
        ...
