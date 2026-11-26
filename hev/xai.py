"""Explicações com as bibliotecas oficiais SHAP e LIME, devolvidas como imagens PNG.

SHAP: summary plot (beeswarm), force plot e dependence plot.
LIME: explanation plot.
Para os agrupamentos, a explicação é feita sobre o modelo substituto que reproduz os grupos.
"""
import base64
import io
import threading
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from lime.lime_tabular import LimeTabularExplainer  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402

from . import dados as d  # noqa: E402
from . import modelos as M  # noqa: E402

plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": "#C9D1DC", "figure.facecolor": "white"})
_LOCK = threading.Lock()


TRAD = {"higher": "aumenta", "lower": "reduz", "base value": "valor base", "High": "Alto", "Low": "Baixo", "Feature value": "Valor da variável"}


def _traduz(fig):
    for ax in fig.axes:
        for t in ax.texts + [ax.xaxis.label, ax.yaxis.label]:
            if t.get_text() in TRAD:
                t.set_text(TRAD[t.get_text()])
        for t in ax.get_yticklabels():
            if t.get_text() in TRAD:
                t.set_text(TRAD[t.get_text()])
    for t in fig.texts:
        if t.get_text() in TRAD:
            t.set_text(TRAD[t.get_text()])


def _png(fig):
    _traduz(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def colunas(tarefa):
    return M.REG_FEATS if tarefa == "reg" else M.FEATS


def nomes(tarefa):
    return [d.NOME[f] for f in colunas(tarefa)]


# ---------------------------------------------------------------- explicadores
@lru_cache(maxsize=None)
def _explicador(tarefa, m):
    X, _, _ = M.base()
    cols = colunas(tarefa)
    bg = shap.sample(X[cols], 60, random_state=M.SEED)
    if tarefa == "classif":
        mod = M.classif(m)[0]
        if m in ("rf", "xgb"):
            return shap.TreeExplainer(mod, data=bg, model_output="probability", feature_perturbation="interventional")
        f = lambda A: mod.predict_proba(pd.DataFrame(np.asarray(A), columns=cols))[:, 1]
        return shap.PermutationExplainer(f, shap.maskers.Independent(bg, max_samples=60), seed=M.SEED)
    if tarefa == "reg":
        mod = M.regressao(m)[0]
        if m in ("rf", "xgb"):
            return shap.TreeExplainer(mod, data=bg, feature_perturbation="interventional")
        f = lambda A: mod.predict(pd.DataFrame(np.asarray(A), columns=cols))
        return shap.PermutationExplainer(f, shap.maskers.Independent(bg, max_samples=60), seed=M.SEED)
    sub = M.agrupamento(m)["sub"]
    return shap.TreeExplainer(sub, data=bg, model_output="probability", feature_perturbation="interventional")


def _valores(tarefa, m, df, grupo=None):
    """Explanation do SHAP para as linhas de df (na classe 1, ou no grupo pedido para agrupamentos)."""
    ex = _explicador(tarefa, m)
    e = ex(df[colunas(tarefa)], silent=True) if isinstance(ex, shap.PermutationExplainer) else ex(df[colunas(tarefa)])
    if e.values.ndim == 3:  # saída por classe
        k = 1 if tarefa == "classif" else grupo
        e = shap.Explanation(e.values[:, :, k], base_values=np.asarray(e.base_values)[:, k] if np.ndim(e.base_values) > 1 else e.base_values,
                             data=e.data)
    return shap.Explanation(np.asarray(e.values), base_values=np.broadcast_to(np.asarray(e.base_values).reshape(-1)[0] if np.ndim(e.base_values) else e.base_values, (len(df),)),
                            data=df[colunas(tarefa)].values, feature_names=nomes(tarefa))


@lru_cache(maxsize=None)
def valores_base(tarefa, m, grupo=None):
    X, _, _ = M.base()
    return _valores(tarefa, m, X, grupo)


def _rotulo_saida(tarefa, grupo=None):
    return {"classif": "probabilidade de doença", "reg": "FC máxima prevista (bpm)"}.get(tarefa, f"probabilidade do Grupo {grupo + 1 if grupo is not None else ''}")


# ---------------------------------------------------------------- SHAP
@lru_cache(maxsize=64)
def summary(tarefa, m, grupo=None):
    e = valores_base(tarefa, m, grupo)
    with _LOCK:
        plt.figure(figsize=(11, 5.1))
        shap.plots.beeswarm(e, max_display=len(e.feature_names), show=False, plot_size=(11, 5.1))
        plt.ylabel("")
        plt.xlabel("")
        return _png(plt.gcf())


@lru_cache(maxsize=128)
def dependence(tarefa, m, feat, grupo=None):
    e = valores_base(tarefa, m, grupo)
    j = colunas(tarefa).index(feat)
    with _LOCK:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        shap.plots.scatter(e[:, j], color=e, ax=ax, show=False)
        ax.set_ylabel(f"SHAP de {d.NOME[feat]}")
        return _png(fig)


@lru_cache(maxsize=256)
def force(tarefa, m, cenario, grupo=None):
    v = dict(cenario)
    df = pd.DataFrame([v])
    e = _valores(tarefa, m, df, grupo)
    feats = colunas(tarefa)
    mostra = np.array([d.val(f, v[f]).replace(" anos", "").replace(" mmHg", "").replace(" mg/dl", "").replace(" bpm", "").replace(" mm", "") for f in feats])
    with _LOCK:
        shap.plots.force(float(e.base_values[0]), e.values[0], mostra, feature_names=nomes(tarefa), matplotlib=True, show=False,
                         figsize=(16, 3.4), text_rotation=20, contribution_threshold=0.04)
        return _png(plt.gcf())


@lru_cache(maxsize=1)
def decision_tree():
    modelo = M.classif("rf")[0]
    arvore = modelo.estimators_[0]
    with _LOCK:
        fig, ax = plt.subplots(figsize=(16, 8))
        plot_tree(
            arvore,
            feature_names=[d.NOME[f] for f in M.FEATS],
            class_names=["Sem doença", "Com doença"],
            filled=True,
            rounded=True,
            proportion=True,
            impurity=False,
            fontsize=8,
            ax=ax,
        )
        ax.set_title("Uma árvore representativa do Random Forest", fontsize=12)
        return _png(fig)


# ---------------------------------------------------------------- LIME
@lru_cache(maxsize=None)
def _lime_explicador(tarefa):
    X, _, _ = M.base()
    cols = colunas(tarefa)
    cat_idx = [i for i, f in enumerate(cols) if f in d.CAT]
    cat_names = {i: [d.CAT[cols[i]].get(int(k), str(k)) for k in sorted(X[cols[i]].unique())] for i in cat_idx}
    # o LIME espera categorias codificadas 0..n-1
    mapas = {cols[i]: {k: j for j, k in enumerate(sorted(X[cols[i]].unique()))} for i in cat_idx}
    Xc = X[cols].copy()
    for f, mp in mapas.items():
        Xc[f] = Xc[f].map(mp)
    modo = "regression" if tarefa == "reg" else "classification"
    classes = {"classif": ["Sem doença", "Com doença"], "nsup": [f"Grupo {k + 1}" for k in range(M.K)]}.get(tarefa)
    ex = LimeTabularExplainer(Xc.values, feature_names=[d.NOME[f] for f in cols], class_names=classes, categorical_features=cat_idx,
                              categorical_names=cat_names, mode=modo, discretize_continuous=True, random_state=M.SEED)
    inv = {f: {j: k for k, j in mp.items()} for f, mp in mapas.items()}
    return ex, mapas, inv


@lru_cache(maxsize=256)
def lime_plot(tarefa, m, cenario, grupo=None):
    v = dict(cenario)
    cols = colunas(tarefa)
    ex, mapas, inv = _lime_explicador(tarefa)
    x = np.array([mapas[f][v[f]] if f in mapas and v[f] in mapas[f] else v[f] for f in cols], dtype=float)

    def decodifica(A):
        df = pd.DataFrame(np.asarray(A), columns=cols)
        for f, mp in inv.items():
            df[f] = df[f].round().clip(0, len(mp) - 1).astype(int).map(mp)
        return df

    if tarefa == "classif":
        mod = M.classif(m)[0]
        fn, label = (lambda A: mod.predict_proba(decodifica(A)[cols])), 1
    elif tarefa == "reg":
        mod = M.regressao(m)[0]
        fn, label = (lambda A: mod.predict(decodifica(A)[cols])), None
    else:
        sub = M.agrupamento(m)["sub"]
        fn, label = (lambda A: sub.predict_proba(decodifica(A)[cols])), grupo
    with _LOCK:
        exp = ex.explain_instance(x, fn, num_features=10, num_samples=1500, labels=(label,) if label is not None else None)
        fig = exp.as_pyplot_figure(label=label) if label is not None else exp.as_pyplot_figure()
        fig.set_size_inches(8, 4.8)
        ax = fig.axes[0]
        alvo = {"classif": "Com doença", "reg": "FC máxima prevista", "nsup": f"Grupo {(grupo or 0) + 1}"}[tarefa]
        ax.set_title(f"LIME · explicação local para: {alvo}", fontsize=11)
        for p in ax.patches:
            p.set_color("#E5484D" if p.get_width() > 0 else "#3D7BF7")
        return _png(fig)


def fatores_shap(tarefa, m, cenario):
    """Devolve os três maiores efeitos positivos e negativos para este cenário."""
    v = dict(cenario)
    df = pd.DataFrame([v])
    efeitos = np.asarray(_valores(tarefa, m, df).values[0]).reshape(-1)
    cols = colunas(tarefa)
    ordem = np.argsort(np.abs(efeitos))[::-1]
    positivos = [(d.NOME[cols[j]], d.val(cols[j], v[cols[j]]), float(efeitos[j])) for j in ordem if efeitos[j] > 0][:3]
    negativos = [(d.NOME[cols[j]], d.val(cols[j], v[cols[j]]), float(efeitos[j])) for j in ordem if efeitos[j] < 0][:3]
    return positivos, negativos


def interpretacao_shap(tarefa, m, cenario, vis="summary", feat=None):
    """Resume em linguagem direta os principais efeitos SHAP do cenário atual."""
    v = dict(cenario)
    df = pd.DataFrame([v])
    e = _valores(tarefa, m, df)
    valores = np.asarray(e.values[0]).reshape(-1)
    cols = colunas(tarefa)
    ordem = np.argsort(np.abs(valores))[::-1]
    positivos = [(d.NOME[cols[j]], float(valores[j]), d.val(cols[j], v[cols[j]])) for j in ordem if valores[j] > 0][:3]
    negativos = [(d.NOME[cols[j]], float(valores[j]), d.val(cols[j], v[cols[j]])) for j in ordem if valores[j] < 0][:3]

    def lista_fatores(fatores):
        itens = [f"{nome} ({valor})" for nome, efeito, valor in fatores]
        if len(itens) < 2:
            return "".join(itens)
        return f"{', '.join(itens[:-1])} e {itens[-1]}"

    texto = ""
    if positivos:
        texto += f"Os fatores que mais aumentaram o risco foram {lista_fatores(positivos)}. "
    if negativos:
        texto += f"Os fatores que mais reduziram o risco foram {lista_fatores(negativos)}. "
    if vis == "dep" and feat:
        j = cols.index(feat)
        sinal = "aumenta" if valores[j] > 0 else "reduz"
        texto += f"Nesta visualização, o valor atual de {d.NOME[feat]} {sinal} a previsão deste paciente."
    return texto


def interpretacao_lime(tarefa, m, cenario, grupo=None):
    """Extrai as regras locais positivas e negativas do LIME."""
    v = dict(cenario)
    cols = colunas(tarefa)
    ex, mapas, inv = _lime_explicador(tarefa)
    x = np.array([mapas[f][v[f]] if f in mapas and v[f] in mapas[f] else v[f] for f in cols], dtype=float)

    def decodifica(A):
        df = pd.DataFrame(np.asarray(A), columns=cols)
        for f, mp in inv.items():
            df[f] = df[f].round().clip(0, len(mp) - 1).astype(int).map(mp)
        return df

    if tarefa == "classif":
        mod = M.classif(m)[0]
        fn = lambda A: mod.predict_proba(decodifica(A)[cols])
        label = 1
    else:
        mod = M.regressao(m)[0]
        fn, label = (lambda A: mod.predict(decodifica(A)[cols]), None)

    exp = ex.explain_instance(x, fn, num_features=5, num_samples=1500, labels=(label,) if label is not None else None)
    regras = exp.as_list(label=label) if label is not None else exp.as_list()
    positivas = [r for r, peso in regras if peso > 0]
    negativas = [r for r, peso in regras if peso < 0]
    texto = ""
    if positivas:
        texto += "As condições que mais empurraram o risco para cima foram " + ", ".join(positivas[:3]) + ". "
    if negativas:
        texto += "As condições que mais empurraram o risco para baixo foram " + ", ".join(negativas[:3]) + ". "
    texto += "Estas são regras locais aproximadas para este cenário."
    return texto


def aquecer():
    """Calcula antes os valores SHAP mais usados, para a primeira tela abrir rápido."""
    for t, ms in M.MODELOS.items():
        for m in ms:
            try:
                if t == "nsup":
                    for g in range(M.K):
                        valores_base(t, m, g)
                else:
                    valores_base(t, m)
            except Exception as exc:  # não impede o app de subir
                print("aquecer", t, m, exc)
