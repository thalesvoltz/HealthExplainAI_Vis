"""Registro dos modelos de classificação: cria cada um sob demanda, uma única vez.

Os modelos treinados aqui são salvos em `data/model_cache/`; ao reiniciar o app, são carregados do disco
em vez de treinados de novo. O arquivo muda de nome quando mudam os dados, os hiperparâmetros ou a biblioteca.
"""
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from hev.dominio import variaveis as V
from hev.modelos.logistico import ModeloLogistico
from hev.modelos.random_forest import ModeloRandomForest
from hev.modelos.xgboost_modelo import ModeloXGBoost
from hev.util.cache import CacheCalculo


@dataclass(frozen=True)
class BaseTreino:
    X: pd.DataFrame
    y: np.ndarray
    pids: list


class RegistroModelos:

    CLASSES = (ModeloLogistico, ModeloRandomForest, ModeloXGBoost)
    NOMES = {c.chave: c.nome for c in CLASSES}
    PADRAO = "lr"
    SEED = 42

    def __init__(self, repositorio, modelo_onnx, dir_cache):
        self._repo = repositorio
        self._onnx = modelo_onnx
        self._dir_cache = Path(dir_cache)
        self._cache = CacheCalculo()
        self._classes = {c.chave: c for c in self.CLASSES}

    # ---------------------------------------------------------------- utilidades
    # Chaves de modelo: "xgb" é o modelo final; "xgb#3" é o modelo da dobra 3 da validação cruzada.
    # Pacientes da base usam sempre a chave da própria dobra (ver chave_paciente), para os números baterem em todas as telas.
    def valida(self, m):
        if isinstance(m, str) and "#" in m:
            base, k = m.split("#", 1)
            if base in self.NOMES and k.isdigit():
                return m
        return m if m in self.NOMES else self.PADRAO

    def raiz(self, m):
        """Chave do modelo sem a dobra ("xgb#3" -> "xgb")."""
        return self.valida(m).split("#", 1)[0]

    def nome(self, m):
        return self.NOMES[self.raiz(m)]

    def chave_paciente(self, m, pid):
        """Chave do modelo que deve prever e explicar este paciente: o da dobra em que ele ficou no teste.

        Para pacientes fora da base, ou modelos sem validação cruzada (Regressão Logística pronta), é o próprio modelo.
        """
        m = self.raiz(m)
        dobras = self.instancia(m).dobras
        if dobras is None:
            return m
        indice = self._indice_pid().get(pid)
        return m if indice is None else f"{m}#{int(dobras[indice])}"

    def _indice_pid(self):
        return self._cache.obter("indice_pid", lambda: {pid: i for i, pid in enumerate(self.base().pids)})

    def base(self) -> BaseTreino:
        def montar():
            P = self._repo.pacientes()
            X = pd.DataFrame([{f: float(r[f]) for f in V.FEATS} for r in P])
            return BaseTreino(X, np.array([int(r["target"]) for r in P]), [r["pid"] for r in P])
        return self._cache.obter("base", montar)

    # ---------------------------------------------------------------- criação dos modelos
    def _criar(self, classe):
        return classe(self._onnx) if classe is ModeloLogistico else classe()

    def _carregar_ou_treinar(self, m):
        modelo = self._criar(self._classes[m])
        b = self.base()
        if not modelo.treinavel:
            return modelo.treinar(b.X, b.y)
        arq = self._dir_cache / f"{m}_{modelo.assinatura(b.X, b.y)}.joblib"
        try:
            return modelo.restaurar(joblib.load(arq))
        except Exception:  # arquivo ausente ou de outra versão: treina de novo
            pass
        modelo.treinar(b.X, b.y)
        try:
            self._dir_cache.mkdir(parents=True, exist_ok=True)
            for antigo in self._dir_cache.glob(f"{m}_*.joblib"):
                antigo.unlink(missing_ok=True)
            joblib.dump(modelo.estado(), arq)
        except OSError as exc:
            print(f"Aviso: não foi possível salvar o modelo {m}: {exc}")
        return modelo

    def instancia(self, m):
        """O objeto do modelo (ModeloClassificacao) já pronto para prever. Aceita chave com dobra ("xgb#3")."""
        m = self.valida(m)
        if "#" in m:
            raiz, k = m.split("#", 1)
            return self._cache.obter(("modelo", m), lambda: self.instancia(raiz).da_dobra(int(k)))
        return self._cache.obter(("modelo", m), lambda: self._carregar_ou_treinar(m))

    modelo = instancia

    # ---------------------------------------------------------------- previsão
    def prever(self, m, v):
        """Risco em % para um cenário (dict com as 13 variáveis)."""
        return float(self.instancia(m).probabilidade(pd.DataFrame([v])[V.FEATS])[0]) * 100

    def prever_lote(self, m, linhas):
        return self.instancia(m).probabilidade(pd.DataFrame(linhas)[V.FEATS]) * 100

    def risco_todos(self, m):
        """Risco (%) de cada paciente da base, o mesmo usado nas métricas: por validação cruzada.

        O modelo final foi treinado com todos os pacientes e "decora" a base (o XGBoost acerta quase todos),
        então as faixas e os gráficos da população usariam um desempenho que não existe em pacientes novos.
        Cada risco aqui vem de um modelo que não viu aquele paciente no treino. Na Regressão Logística
        (modelo pronto) é a própria previsão do modelo.
        """
        m = self.raiz(m)

        def calcular():
            b = self.base()
            return dict(zip(b.pids, np.asarray(self.instancia(m).prob_validacao) * 100))
        return self._cache.obter(("risco_todos", m), calcular)

    # ---------------------------------------------------------------- desempenho
    def metricas(self, m):
        m = self.raiz(m)

        def calcular():
            y = self.base().y
            p = self.instancia(m).prob_validacao
            yh = (p >= 0.5).astype(int)
            vp, fn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 1)).sum())
            fp, vn = int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 0)).sum())
            fpr, tpr, _ = roc_curve(y, p)
            return {"auc": roc_auc_score(y, p), "acc": accuracy_score(y, yh), "sens": vp / (vp + fn), "espec": vn / (vn + fp),
                    "f1": f1_score(y, yh), "conf": {"vp": vp, "fn": fn, "fp": fp, "vn": vn},
                    "roc": [{"fpr": a, "tpr": b} for a, b in zip(fpr, tpr)], "p": p, "y": y,
                    "aval": "Na base toda (modelo pronto: não foi treinado aqui)" if not self._classes[m].treinavel else "Validação cruzada de 5 partes"}
        return self._cache.obter(("metricas", m), calcular)
