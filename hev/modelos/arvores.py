"""Base dos modelos de árvores: o SHAP usa o TreeExplainer, rápido e exato para árvores."""
import shap

from hev.modelos.base import ModeloClassificacao


class ModeloArvores(ModeloClassificacao):

    def explicador_shap(self, fundo):
        return shap.TreeExplainer(self.estimador, data=fundo, model_output="probability", feature_perturbation="interventional")
