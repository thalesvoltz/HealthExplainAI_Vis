"""Formatação de números no padrão brasileiro e faixas de risco."""
from dataclasses import dataclass

from . import variaveis as V


class Formatador:
    """Converte números e códigos da base em texto para a tela."""

    @staticmethod
    def nf(valor, casas=0) -> str:
        s = f"{float(valor):,.{casas}f}"
        return s.replace(",", "X").replace(".", ",").replace("X", ".")

    @classmethod
    def pct(cls, valor, casas=0) -> str:
        return cls.nf(valor, casas) + "%"

    @classmethod
    def val(cls, f, valor) -> str:
        """Valor de uma variável com unidade, ou o rótulo da categoria."""
        if valor is None or valor == "":
            return "—"
        if f in V.CAT:
            return V.CAT[f].get(int(round(float(valor))), str(valor))
        return (cls.nf(valor, 1) if f == "oldpeak" else cls.nf(valor, 0)) + V.UN.get(f, "")


@dataclass(frozen=True)
class FaixaRisco:
    """Faixa do semáforo. Os limites (em %) ficam em LIMITES: cortes definidos pela ferramenta, sem base clínica, que o médico poderá recalibrar."""

    k: str
    t: str
    cls: str
    cor: str

    LIMITES = {"moderado": 30, "alto": 60}  # atributo de classe (sem anotação), não é campo do dataclass

    @classmethod
    def de(cls, p) -> "FaixaRisco":
        """p em %."""
        if p < cls.LIMITES["moderado"]:
            return _BAIXO
        if p < cls.LIMITES["alto"]:
            return _MODERADO
        return _ALTO

    @classmethod
    def descricao(cls) -> str:
        """Texto das faixas atuais, gerado dos limites (acompanha uma recalibração)."""
        m, a = cls.LIMITES["moderado"], cls.LIMITES["alto"]
        return f"Verde abaixo de {m}%, Amarelo de {m}% a {a}%, Vermelho a partir de {a}%."


_BAIXO = FaixaRisco("baixo", "Baixo risco", "b-baixo", "#22B266")
_MODERADO = FaixaRisco("mod", "Risco moderado", "b-mod", "#F29A1F")
_ALTO = FaixaRisco("alto", "Alto risco", "b-alto", "#E5484D")
