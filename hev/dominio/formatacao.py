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
    """Faixa da sinaleira (verde, amarelo, vermelho), definida por módulo.

    Os limites (em %) ficam em LIMITES e foram adaptados da literatura médica (ver FUNDAMENTO e a página de Metadados):
    - cardio: categorias de probabilidade de doença coronariana obstrutiva da Diretriz de Síndrome Coronariana Crônica
      da SBC (2025), alinhadas às da ESC (2024): até 15% (muito baixa e baixa), > 15% a 50% (moderada), > 50% (alta e muito alta).
    - mama: probabilidades de malignidade das categorias do BI-RADS (ACR, 5ª ed., 2013): até 2% (categoria 3 ou menor),
      > 2% a 50% (4A e 4B), > 50% (4C e 5).
    As diretrizes tratam da estimativa clínica (pré-teste) ou do laudo do radiologista; aqui os mesmos limites são aplicados
    à probabilidade estimada pelo modelo. É uma adaptação, não validada clinicamente para estes modelos.
    """

    k: str
    t: str
    cls: str
    cor: str

    # limite superior (inclusivo) do verde e do amarelo, em %: verde <= moderado < amarelo <= alto < vermelho
    LIMITES = {"cardio": {"moderado": 15, "alto": 50}, "mama": {"moderado": 2, "alto": 50}}

    @classmethod
    def de(cls, p, area="cardio") -> "FaixaRisco":
        """p em %."""
        lim, faixas = cls.LIMITES[area], _FAIXAS[area]
        if p <= lim["moderado"]:
            return faixas["baixo"]
        if p <= lim["alto"]:
            return faixas["mod"]
        return faixas["alto"]

    @classmethod
    def da_chave(cls, k, area="cardio") -> "FaixaRisco":
        return _FAIXAS[area][k]

    @classmethod
    def rotulos(cls, area="cardio"):
        """[(chave, texto)] do vermelho para o verde, para os cartões de contagem."""
        return [(k, _FAIXAS[area][k].t) for k in ("alto", "mod", "baixo")]

    @classmethod
    def descricao(cls, area="cardio") -> str:
        """Texto das faixas, gerado dos limites."""
        m, a = cls.LIMITES[area]["moderado"], cls.LIMITES[area]["alto"]
        base = FUNDAMENTO[area]["curto"]
        return f"Verde até {m}%, Amarelo acima de {m}% até {a}%, Vermelho acima de {a}%. {base}"


_FAIXAS = {
    "cardio": {"baixo": FaixaRisco("baixo", "Baixo risco", "b-baixo", "#22B266"),
               "mod": FaixaRisco("mod", "Risco moderado", "b-mod", "#F29A1F"),
               "alto": FaixaRisco("alto", "Alto risco", "b-alto", "#E5484D")},
    # no BI-RADS, as categorias 4A e 4B já indicam biópsia: o amarelo não pode sugerir "só observar"
    "mama": {"baixo": FaixaRisco("baixo", "Baixa suspeita", "b-baixo", "#22B266"),
             "mod": FaixaRisco("mod", "Suspeita, investigar", "b-mod", "#F29A1F"),
             "alto": FaixaRisco("alto", "Alta suspeita", "b-alto", "#E5484D")},
}

# Justificativa das faixas, mostrada nos Metadados e nos ícones de ajuda. As refs. apontam para data/references.json.
FUNDAMENTO = {
    "cardio": {
        "curto": "Faixas adaptadas das categorias de probabilidade de doença coronariana obstrutiva da Diretriz de Síndrome Coronariana Crônica da SBC (2025) e da ESC (2024), aplicadas à probabilidade estimada pelo modelo. Não são pontos de corte validados clinicamente.",
        "tabela": [("Verde", "até 15%", "Muito baixa (≤ 5%) e baixa (> 5% a 15%)"),
                   ("Amarelo", "acima de 15% até 50%", "Moderada (> 15% a 50%)"),
                   ("Vermelho", "acima de 50%", "Alta (> 50% a 85%) e muito alta (> 85%)")],
        "coluna": "Categoria da diretriz (SBC 2025 / ESC 2024)",
        "texto": [
            "As faixas das sinaleiras foram adaptadas da Diretriz de Síndrome Coronariana Crônica da Sociedade Brasileira de Cardiologia (2025), "
            "que classifica a probabilidade de doença coronariana obstrutiva, com as mesmas categorias da diretriz da Sociedade Europeia de Cardiologia (2024). "
            "O desfecho é o mesmo do modelo: obstrução coronariana (estenose > 50% na angiografia).",
            "Diferença declarada: a diretriz trata da probabilidade pré-teste, estimada pelo médico antes dos exames a partir de sexo, idade, sintomas e fatores de risco. "
            "Neste painel, os limites são aplicados à probabilidade estimada pelo modelo, que também considera resultados de exames (teste de esforço, cintilografia, fluoroscopia). "
            "A adaptação não foi validada clinicamente para estes modelos.",
            "Não há limiar universal para modelos de predição: o corte adequado depende do contexto clínico. Por isso os limites ficam documentados e "
            "configuráveis no código, e sua justificativa é relatada como recomenda o TRIPOD+AI.",
        ],
        "refs": ["G1", "G2", "G4", "G5"],
    },
    "mama": {
        "curto": "Faixas adaptadas das probabilidades de malignidade das categorias do BI-RADS (ACR), aplicadas à probabilidade estimada pelo modelo. A ferramenta não atribui categoria BI-RADS às imagens.",
        "tabela": [("Verde", "até 2%", "Categoria 3 ou menor (provavelmente benigno, ≤ 2%)"),
                   ("Amarelo", "acima de 2% até 50%", "Categorias 4A (> 2% a 10%) e 4B (> 10% a 50%)"),
                   ("Vermelho", "acima de 50%", "Categorias 4C (> 50% a < 95%) e 5 (≥ 95%)")],
        "coluna": "Categoria do BI-RADS (ACR, 5ª ed.)",
        "texto": [
            "As faixas das sinaleiras foram adaptadas das probabilidades de malignidade associadas às categorias do BI-RADS (Breast Imaging Reporting and Data System), "
            "do Colégio Americano de Radiologia, padrão de laudo em mamografia e ultrassonografia de mama.",
            "Diferença declarada: no BI-RADS, a categoria é atribuída pelo radiologista a partir de critérios da imagem. O BreastMNIST só informa se a imagem é maligna "
            "ou benigna/normal, sem categoria BI-RADS. Os limites são aplicados à probabilidade estimada pelo modelo: uma imagem com 8% no modelo não é uma lesão BI-RADS 4A. "
            "A adaptação não foi validada clinicamente.",
            "No BI-RADS, as categorias 4A e 4B já indicam biópsia. Por isso o amarelo aparece como \"Suspeita, investigar\", e não como risco a observar.",
            "Não há limiar universal para modelos de predição; a justificativa dos limites é relatada como recomenda o TRIPOD+AI.",
        ],
        "refs": ["G3", "G4", "G5"],
    },
}
