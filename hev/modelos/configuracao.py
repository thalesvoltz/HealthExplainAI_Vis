"""Configuração de treino escolhida na página Calibragem do Modelo: variáveis, validação e hiperparâmetros."""
import hashlib
from dataclasses import dataclass

from hev.dominio import variaveis as V


@dataclass(frozen=True)
class Hiper:
    """Um hiperparâmetro que o usuário pode ajustar, com o texto curto que explica o efeito dele.

    `opcoes` é uma lista de (valor, rótulo): a tela mostra botões lado a lado.
    Sem `opcoes`, a tela mostra um controle deslizante de `minimo` a `maximo`.
    """
    param: str
    rotulo: str
    padrao: object
    ajuda: str
    opcoes: tuple = ()
    minimo: float = 0
    maximo: float = 0
    passo: float = 1

    def valida(self, valor):
        """Volta ao padrão se o valor não for aceito (protege contra entradas fora da lista ou da faixa)."""
        if self.opcoes:
            return next((v for v, _ in self.opcoes if v == valor), self.padrao)
        try:
            x = type(self.padrao)(valor)
        except (TypeError, ValueError):
            return self.padrao
        return x if self.minimo <= x <= self.maximo else self.padrao


@dataclass(frozen=True)
class ConfigTreino:
    """Configuração imutável: comparada por valor, gera uma chave curta usada nos caches em memória e em disco."""

    variaveis: tuple = tuple(V.FEATS)
    dobras: int = 5
    hiper: tuple = ()  # ((chave_do_modelo, ((parâmetro, valor), ...)), ...)
    DOBRAS = (3, 5, 10)

    @classmethod
    def criar(cls, variaveis, dobras, hiper):
        variaveis = tuple(f for f in V.FEATS if f in set(variaveis))  # sempre na ordem do dicionário
        dobras = int(dobras) if int(dobras) in cls.DOBRAS else 5
        return cls(variaveis, dobras, tuple(sorted((m, tuple(sorted(p.items()))) for m, p in hiper.items())))

    def de(self, m) -> dict:
        """Hiperparâmetros de um modelo, como dicionário."""
        return dict(dict(self.hiper).get(m, ()))

    @property
    def todas_variaveis(self):
        return list(self.variaveis) == V.FEATS

    def chave(self) -> str:
        return hashlib.sha1(repr((self.variaveis, self.dobras, self.hiper)).encode()).hexdigest()[:10]

    @staticmethod
    def proporcao(dobras):
        """(% de treino, % de teste) de cada rodada da validação cruzada."""
        teste = round(100 / dobras)
        return 100 - teste, teste
