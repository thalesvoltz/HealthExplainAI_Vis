"""Modelos dos dados clínicos (base Cleveland, 297 pacientes).

Três tarefas, cada uma com mais de um modelo à escolha:
- Classificação: doença coronariana (estenose > 50%) sim ou não.
- Regressão: frequência cardíaca máxima no esforço (thalach), a partir das outras 12 variáveis.
- Não supervisionado: grupos de pacientes parecidos (3 grupos), sem usar o desfecho.

A regressão logística é o modelo pronto do Hugging Face (saiyko/heart-disease-onnx).
Os demais são treinados aqui com scikit-learn e XGBoost. O desempenho é sempre medido
com validação cruzada de 5 partes, para não avaliar o modelo nos mesmos pacientes do treino.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from . import dados as d

SEED = 42
FEATS = d.FEATS
REG_ALVO = "thalach"
REG_FEATS = [f for f in FEATS if f != REG_ALVO]
K = 3

TAREFAS = {"classif": "Classificação", "reg": "Regressão", "nsup": "Não supervisionado"}
MODELOS = {
    "classif": {"lr": "Regressão Logística", "rf": "Random Forest", "xgb": "XGBoost"},
    "reg": {"lin": "Regressão linear", "rf": "Random Forest", "xgb": "XGBoost"},
    "nsup": {"kmeans": "K-means", "hier": "Agrupamento hierárquico", "gmm": "Mistura gaussiana (GMM)"},
}
PADRAO = {"classif": "lr", "reg": "rf", "nsup": "kmeans"}


def nome(tarefa, modelo):
    return MODELOS[tarefa][modelo]


@lru_cache(maxsize=None)
def base():
    P = d.pacientes()
    X = pd.DataFrame([{f: float(r[f]) for f in FEATS} for r in P])
    pids = [r["pid"] for r in P]
    y = np.array([int(r["target"]) for r in P])
    return X, y, pids


class _OnnxLR:
    """Envelope do modelo pronto ONNX com a mesma interface do scikit-learn."""
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=FEATS)
        p = d.prever(df)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _novo_classif(m):
    if m == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=3, random_state=SEED)
    if m == "xgb":
        return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=SEED, eval_metric="logloss")
    if m == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.05, max_iter=3000, random_state=SEED))
    raise ValueError(m)


def _novo_reg(m):
    if m == "lin":
        return make_pipeline(StandardScaler(), LinearRegression())
    if m == "rf":
        return RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=SEED)
    if m == "xgb":
        return XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=SEED)
    raise ValueError(m)


@lru_cache(maxsize=None)
def classif(m):
    """Devolve (modelo treinado, probabilidades por validação cruzada)."""
    X, y, _ = base()
    if m == "lr":
        mod = _OnnxLR()
        p_cv = mod.predict_proba(X)[:, 1]  # modelo pronto: não foi treinado aqui
        return mod, p_cv
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p_cv = cross_val_predict(_novo_classif(m), X, y, cv=cv, method="predict_proba")[:, 1]
    mod = _novo_classif(m).fit(X, y)
    return mod, p_cv


@lru_cache(maxsize=None)
def regressao(m):
    X, _, _ = base()
    Xr, yr = X[REG_FEATS], X[REG_ALVO].values
    p_cv = cross_val_predict(_novo_reg(m), Xr, yr, cv=KFold(5, shuffle=True, random_state=SEED))
    return _novo_reg(m).fit(Xr, yr), p_cv


@lru_cache(maxsize=None)
def agrupamento(m):
    """Agrupa os pacientes e treina um modelo substituto (Random Forest) que reproduz os grupos.
    O substituto permite atribuir um grupo a um cenário novo e explicar o agrupamento com SHAP e LIME."""
    X, y, _ = base()
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    if m == "kmeans":
        lab = KMeans(K, n_init=20, random_state=SEED).fit_predict(Z)
    elif m == "hier":
        lab = AgglomerativeClustering(K, linkage="ward").fit_predict(Z)
    elif m == "gmm":
        lab = GaussianMixture(K, covariance_type="full", random_state=SEED, n_init=5).fit_predict(Z)
    else:
        raise ValueError(m)
    # numera os grupos pela proporção de doença (Grupo 1 = menor), para a leitura ficar estável
    ordem = np.argsort([y[lab == g].mean() for g in range(K)])
    lab = np.array([int(np.where(ordem == g)[0][0]) for g in lab])
    sub = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=SEED).fit(X, lab)
    pca = PCA(2, random_state=SEED).fit(Z)
    return {"lab": lab, "sub": sub, "scaler": sc, "pca": pca, "xy": pca.transform(Z),
            "fiel": float((sub.predict(X) == lab).mean()), "silhueta": float(silhouette_score(Z, lab))}


# ---------------------------------------------------------------- previsão para um cenário
def prever(tarefa, m, v):
    """Classificação: risco em %; regressão: FC máx prevista (bpm); agrupamento: (grupo, probabilidades)."""
    if tarefa == "classif":
        return float(classif(m)[0].predict_proba(pd.DataFrame([v])[FEATS])[0, 1]) * 100
    if tarefa == "reg":
        return float(regressao(m)[0].predict(pd.DataFrame([v])[REG_FEATS])[0])
    g = agrupamento(m)
    pr = g["sub"].predict_proba(pd.DataFrame([v])[FEATS])[0]
    return int(np.argmax(pr)), pr


def prever_lote(tarefa, m, linhas):
    df = pd.DataFrame(linhas)
    if tarefa == "classif":
        return classif(m)[0].predict_proba(df[FEATS])[:, 1] * 100
    if tarefa == "reg":
        return regressao(m)[0].predict(df[REG_FEATS])
    return agrupamento(m)["sub"].predict(df[FEATS])


def risco_todos(m):
    """Risco (%) de todos os pacientes pelo modelo de classificação escolhido (modelo final)."""
    X, _, pids = base()
    return dict(zip(pids, classif(m)[0].predict_proba(X)[:, 1] * 100))


# ---------------------------------------------------------------- desempenho
def metricas_classif(m):
    _, y, _ = base()
    p = classif(m)[1]
    yh = (p >= 0.5).astype(int)
    vp, fn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 1)).sum())
    fp, vn = int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 0)).sum())
    fpr, tpr, _ = roc_curve(y, p)
    return {"auc": roc_auc_score(y, p), "acc": accuracy_score(y, yh), "sens": vp / (vp + fn), "espec": vn / (vn + fp),
            "f1": f1_score(y, yh), "conf": {"vp": vp, "fn": fn, "fp": fp, "vn": vn},
            "roc": [{"fpr": a, "tpr": b} for a, b in zip(fpr, tpr)], "p": p, "y": y,
            "aval": "Na base toda (modelo pronto: não foi treinado aqui)" if m == "lr" else "Validação cruzada de 5 partes"}


def metricas_reg(m):
    X, _, _ = base()
    y, p = X[REG_ALVO].values, regressao(m)[1]
    return {"mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": r2_score(y, p), "y": y, "p": p}


def perfil_grupos(m):
    X, y, _ = base()
    g = agrupamento(m)
    lab = g["lab"]
    out = []
    for k in range(K):
        idx = lab == k
        out.append({"grupo": k, "n": int(idx.sum()), "doenca": float(y[idx].mean()),
                    "medias": {f: float(X.loc[idx, f].mean()) for f in FEATS},
                    "z": {f: float((X.loc[idx, f].mean() - X[f].mean()) / (X[f].std() or 1)) for f in FEATS}})
    return out
