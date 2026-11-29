"""Classe base das páginas."""
from abc import ABC, abstractmethod


class Pagina(ABC):
    """Uma página só monta componentes Dash; os callbacks ficam em `hev/callbacks`."""

    def __init__(self, servicos):
        self.s = servicos
        self.c = servicos.componentes

    @abstractmethod
    def render(self, **kwargs) -> list:
        ...
