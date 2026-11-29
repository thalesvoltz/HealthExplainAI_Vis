"""XGBoost treinado aqui."""
from xgboost import XGBClassifier

from hev.modelos.arvores import ModeloArvores


class ModeloXGBoost(ModeloArvores):

    chave = "xgb"
    nome = "XGBoost"

    def _novo_estimador(self):
        return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                             random_state=self.SEED, eval_metric="logloss")

    def _ajustar_para_previsao(self):
        self.estimador.set_params(n_jobs=1)  # previsões de poucas linhas: 1 thread é mais rápido

    @staticmethod
    def versao_biblioteca():
        import sklearn
        import xgboost
        return f"{sklearn.__version__}-{xgboost.__version__}"
