"""Random Forest treinado aqui com scikit-learn."""
from sklearn.ensemble import RandomForestClassifier

from hev.modelos.arvores import ModeloArvores


class ModeloRandomForest(ModeloArvores):

    chave = "rf"
    nome = "Random Forest"
    mostra_arvore = True

    def _novo_estimador(self):
        # n_jobs=-1: treina com todos os núcleos
        return RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=3, random_state=self.SEED, n_jobs=-1)

    def _ajustar_para_previsao(self):
        # Para prever um paciente, abrir várias threads custa ~100 ms; com 1 thread leva poucos ms.
        self.estimador.set_params(n_jobs=1)

    def arvore_exemplo(self):
        """Uma das 300 árvores, para ilustrar como o modelo decide."""
        return self.estimador.estimators_[0]
