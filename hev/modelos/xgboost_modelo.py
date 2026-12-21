"""XGBoost treinado aqui."""
from xgboost import XGBClassifier

from hev.modelos.arvores import ModeloArvores
from hev.modelos.configuracao import Hiper


class ModeloXGBoost(ModeloArvores):

    chave = "xgb"
    nome = "XGBoost"
    HIPER = (
        Hiper("n_estimators", "Número de Árvores", 200,
              "Quantas árvores são somadas, uma depois da outra. Precisa combinar com a taxa de aprendizado: "
              "taxas menores pedem mais árvores.",
              minimo=50, maximo=500, passo=50),
        Hiper("max_depth", "Profundidade Máxima", 3,
              "Tamanho de cada árvore. No XGBoost as árvores costumam ser rasas (2 a 4): cada uma corrige só um pedaço do erro.",
              minimo=1, maximo=8, passo=1),
        Hiper("learning_rate", "Taxa de Aprendizado", 0.05,
              "Quanto cada nova árvore pesa no resultado final. Com 0,05, cada árvore contribui com 5% da correção. "
              "Valores menores aprendem devagar e precisam de mais árvores, mas costumam errar menos.",
              opcoes=((0.01, "0,01"), (0.05, "0,05"), (0.1, "0,1"), (0.2, "0,2"), (0.3, "0,3"))),
    )

    def _novo_estimador(self):
        return XGBClassifier(n_estimators=self.hiper["n_estimators"], max_depth=self.hiper["max_depth"], learning_rate=self.hiper["learning_rate"],
                             subsample=0.9, colsample_bytree=0.9, objective="binary:logistic", random_state=self.SEED, eval_metric="logloss")

    def _ajustar_para_previsao(self):
        self.estimador.set_params(n_jobs=1)  # previsões de poucas linhas: 1 thread é mais rápido

    @staticmethod
    def versao_biblioteca():
        import sklearn
        import xgboost
        return f"{sklearn.__version__}-{xgboost.__version__}"
