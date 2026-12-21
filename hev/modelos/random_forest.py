"""Random Forest treinado aqui com scikit-learn."""
from sklearn.ensemble import RandomForestClassifier

from hev.modelos.arvores import ModeloArvores
from hev.modelos.configuracao import Hiper


class ModeloRandomForest(ModeloArvores):

    chave = "rf"
    nome = "Random Forest"
    mostra_arvore = True
    HIPER = (
        Hiper("n_estimators", "Número de Árvores", 300,
              "Seleção da quantidade de árvores. Mais árvores deixam o resultado mais estável, mas o treino fica mais lento. "
              "Acima de cerca de 200, o ganho costuma ser pequeno.",
              minimo=50, maximo=500, passo=50),
        Hiper("max_depth", "Profundidade Máxima", 5,
              "Quantas perguntas seguidas cada árvore pode fazer até decidir. Árvores rasas são mais simples, "
              "muito profundas podem decorar os pacientes do treino e errar em pacientes novos.",
              minimo=2, maximo=12, passo=1),
    )

    def _novo_estimador(self):
        # n_jobs=-1: treina com todos os núcleos
        return RandomForestClassifier(n_estimators=self.hiper["n_estimators"], max_depth=self.hiper["max_depth"], min_samples_leaf=3,
                                      random_state=self.SEED, n_jobs=-1)

    def _ajustar_para_previsao(self):
        # Para prever um paciente, abrir várias threads custa ~100 ms; com 1 thread leva poucos ms.
        self.estimador.set_params(n_jobs=1)

    def arvore_exemplo(self):
        """Uma das árvores, para ilustrar como o modelo decide."""
        return self.estimador.estimators_[0]
