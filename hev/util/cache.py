"""Cache seguro para várias requisições ao mesmo tempo."""
import threading
from collections import OrderedDict


class CacheCalculo:
    """Calcula cada chave uma única vez, mesmo quando várias requisições pedem a mesma coisa juntas.

    O `functools.lru_cache` não tem trava: duas requisições simultâneas treinavam o mesmo modelo duas vezes.
    Aqui a segunda espera a primeira terminar e reaproveita o resultado. Com `maximo`, descarta o mais antigo.
    """

    def __init__(self, maximo=None):
        self._maximo = maximo
        self._valores = OrderedDict()
        self._travas = {}
        self._trava = threading.Lock()

    def obter(self, chave, calcular):
        with self._trava:
            if chave in self._valores:
                self._valores.move_to_end(chave)
                return self._valores[chave]
            trava = self._travas.setdefault(chave, threading.Lock())
        with trava:
            with self._trava:
                if chave in self._valores:
                    return self._valores[chave]
            valor = calcular()
            with self._trava:
                self._valores[chave] = valor
                self._travas.pop(chave, None)
                if self._maximo and len(self._valores) > self._maximo:
                    self._valores.popitem(last=False)
            return valor
