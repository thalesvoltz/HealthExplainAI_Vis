"""Registro dos modelos de classificação: cria cada um sob demanda, uma única vez por configuração.

Os modelos treinados aqui são salvos em `data/model_cache/`; ao reiniciar o app, são carregados do disco
em vez de treinados de novo. O arquivo muda de nome quando mudam os dados, as variáveis, as dobras,
os hiperparâmetros ou a biblioteca.

A configuração (variáveis, dobras e hiperparâmetros) é escolhida na página Calibragem do Modelo e vale para o app
inteiro. Ao aplicar uma nova, os caches em memória deixam de valer: tudo que depende dos modelos usa `versao` na chave.
"""
import threading
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from hev.dominio import variaveis as V
from hev.modelos.configuracao import ConfigTreino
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
    MIN_VARIAVEIS = 2
    GUARDA_EM_DISCO = 6  # arquivos de modelo mantidos por tipo (o padrão e as últimas calibragens)

    def __init__(self, repositorio, modelo_onnx, dir_cache):
        self._repo = repositorio
        self._onnx = modelo_onnx
        self._dir_cache = Path(dir_cache)
        self._classes = {c.chave: c for c in self.CLASSES}
        self._fixo = CacheCalculo()  # o que não depende da configuração (a base de pacientes)
        self._cache = CacheCalculo()
        self._trava = threading.Lock()
        self.config = self.config_padrao()

    # ---------------------------------------------------------------- configuração
    @classmethod
    def config_padrao(cls) -> ConfigTreino:
        return ConfigTreino.criar(V.FEATS, 5, {c.chave: c.hiper_padrao() for c in cls.CLASSES})

    @property
    def versao(self) -> str:
        """Chave da configuração atual: entra nas chaves de cache de tudo que depende dos modelos."""
        return self.config.chave()

    @property
    def variaveis(self) -> list:
        return list(self.config.variaveis)

    @property
    def personalizado(self) -> bool:
        return self.config != self.config_padrao()

    def aplicar(self, config: ConfigTreino) -> bool:
        """Troca a configuração; os modelos são treinados de novo na próxima vez que forem pedidos. True se mudou."""
        if len(config.variaveis) < self.MIN_VARIAVEIS:
            raise ValueError(f"Escolha pelo menos {self.MIN_VARIAVEIS} variáveis.")
        with self._trava:
            if config == self.config:
                return False
            self.config = config
            self._cache = CacheCalculo()
        return True

    def hiper_da_classe(self, m):
        return self._classes[self.raiz(m)].HIPER

    def resumo_config(self):
        """Frase curta da configuração atual, para mostrar nos painéis."""
        c = self.config
        treino, teste = ConfigTreino.proporcao(c.dobras)
        return (f"{len(c.variaveis)} de {len(V.FEATS)} variáveis · validação cruzada de {c.dobras} partes "
                f"(treino {treino}% e teste {teste}%)")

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
        k = None if indice is None else int(dobras[indice])
        return m if k is None or k >= self.config.dobras else f"{m}#{k}"

    def _indice_pid(self):
        return self._fixo.obter("indice_pid", lambda: {pid: i for i, pid in enumerate(self.base().pids)})

    def base(self) -> BaseTreino:
        """Todos os pacientes com as 13 variáveis; cada modelo usa só as colunas da configuração."""
        def montar():
            P = self._repo.pacientes()
            X = pd.DataFrame([{f: float(r[f]) for f in V.FEATS} for r in P])
            return BaseTreino(X, np.array([int(r["target"]) for r in P]), [r["pid"] for r in P])
        return self._fixo.obter("base", montar)

    # ---------------------------------------------------------------- criação dos modelos
    def _criar(self, classe, config):
        args = dict(variaveis=config.variaveis, hiper=config.de(classe.chave), dobras=config.dobras)
        return classe(self._onnx, **args) if classe is ModeloLogistico else classe(**args)

    def _carregar_ou_treinar(self, m, config):
        modelo = self._criar(self._classes[m], config)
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
            joblib.dump(modelo.estado(), arq)
            antigos = sorted(self._dir_cache.glob(f"{m}_*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
            for velho in antigos[self.GUARDA_EM_DISCO:]:
                velho.unlink(missing_ok=True)
        except OSError as exc:
            print(f"Aviso: não foi possível salvar o modelo {m}: {exc}")
        return modelo

    def instancia(self, m):
        """O objeto do modelo (ModeloClassificacao) já pronto para prever. Aceita chave com dobra ("xgb#3")."""
        m = self.valida(m)
        cache, config = self._cache, self.config  # lidos juntos: uma calibragem no meio não mistura configurações
        if "#" in m:
            raiz, k = m.split("#", 1)
            return cache.obter(("modelo", m), lambda: self.instancia(raiz).da_dobra(int(k)))
        return cache.obter(("modelo", m), lambda: self._carregar_ou_treinar(m, config))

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
        publicada (modelo pronto) é a própria previsão do modelo.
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
            modelo = self.instancia(m)
            p = modelo.prob_validacao
            yh = (p >= 0.5).astype(int)
            vp, fn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 1)).sum())
            fp, vn = int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 0)).sum())
            fpr, tpr, _ = roc_curve(y, p)
            aval = "" if not modelo.treinavel else f"Validação cruzada de {modelo.n_dobras} partes"
            return {"auc": roc_auc_score(y, p), "acc": accuracy_score(y, yh), "sens": vp / (vp + fn), "espec": vn / (vn + fp), "prec": vp / (vp + fp or 1),
                    "f1": f1_score(y, yh), "conf": {"vp": vp, "fn": fn, "fp": fp, "vn": vn},
                    "roc": [{"fpr": a, "tpr": b} for a, b in zip(fpr, tpr)], "p": p, "y": y, "aval": aval}
        return self._cache.obter(("metricas", m), calcular)
