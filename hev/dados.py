"""Carga dos dados e execução do modelo pronto de cardiologia (saiyko/heart-disease-onnx).

O modelo NÃO é treinado aqui: o arquivo ONNX publicado no Hugging Face é só executado.
As explicações SHAP são exatas, porque o modelo é uma regressão logística: usamos os
parâmetros (média, escala e coeficientes) gravados no próprio arquivo ONNX.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data"
ONNX_PATH = RAIZ / "models" / "saiyko_model.onnx"

FEATS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
NOME = {"age": "Idade", "sex": "Sexo", "cp": "Tipo de dor no peito", "trestbps": "Pressão em repouso", "chol": "Colesterol",
        "fbs": "Glicemia de jejum", "restecg": "ECG em repouso", "thalach": "FC máxima no esforço", "exang": "Angina no exercício",
        "oldpeak": "Depressão do ST", "slope": "Inclinação do ST", "ca": "Vasos com contraste", "thal": "Cintilografia (tálio)"}
CAT = {"sex": {0: "Feminino", 1: "Masculino"},
       "cp": {1: "Angina típica", 2: "Angina atípica", 3: "Dor não anginosa", 4: "Assintomático"},
       "fbs": {0: "Até 120 mg/dl", 1: "Acima de 120 mg/dl"},
       "restecg": {0: "Normal", 1: "Alteração ST-T", 2: "Hipertrofia VE"},
       "exang": {0: "Não", 1: "Sim"},
       "slope": {1: "Ascendente", 2: "Plana", 3: "Descendente"},
       "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
       "thal": {3: "Normal", 6: "Defeito fixo", 7: "Defeito reversível"}}
UN = {"age": " anos", "trestbps": " mmHg", "chol": " mg/dl", "thalach": " bpm", "oldpeak": " mm"}
RANGE = {"age": (29, 80, 1), "trestbps": (90, 200, 1), "chol": (120, 570, 1), "thalach": (70, 205, 1), "oldpeak": (0, 6.2, 0.1)}
REF = {"trestbps": "ref. < 120", "chol": "ref. < 200", "oldpeak": "ref. 0"}
DESC = {"age": "Idade em anos.", "sex": "Sexo registrado no estudo.",
        "cp": "Tipo de dor no peito relatada: angina típica, angina atípica, dor não anginosa ou sem dor.",
        "trestbps": "Pressão arterial sistólica em repouso, na admissão.", "chol": "Colesterol sérico total.",
        "fbs": "Glicemia de jejum acima de 120 mg/dl.", "restecg": "Resultado do eletrocardiograma em repouso.",
        "thalach": "Frequência cardíaca máxima atingida no teste de esforço.", "exang": "Angina provocada pelo exercício.",
        "oldpeak": "Depressão do segmento ST no esforço em relação ao repouso.",
        "slope": "Inclinação do segmento ST no pico do esforço.",
        "ca": "Número de vasos principais (0 a 3) vistos na fluoroscopia.", "thal": "Resultado da cintilografia com tálio."}
NUMF = [f for f in FEATS if f in RANGE]
CATF = [f for f in FEATS if f in CAT]
# Codificação que o modelo espera (card do saiyko), a partir dos códigos originais da UCI
ENC = {"cp": {1: 3, 2: 1, 3: 2, 4: 0}, "restecg": {0: 1, 1: 2, 2: 0}, "slope": {1: 2, 2: 1, 3: 0}, "thal": {3: 2, 6: 1, 7: 3}}


def nf(v, d=0):
    s = f"{float(v):,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(v, d=0):
    return nf(v, d) + "%"


def val(f, v):
    if v is None or v == "":
        return "—"
    if f in CAT:
        return CAT[f].get(int(round(float(v))), str(v))
    return (nf(v, 1) if f == "oldpeak" else nf(v, 0)) + UN.get(f, "")


def faixa(p):
    """Faixa de risco (p em %): verde < 30, âmbar 30 a 60, vermelho >= 60."""
    if p < 30:
        return {"k": "baixo", "t": "Baixo risco", "cls": "b-baixo", "cor": "#22B266"}
    if p < 60:
        return {"k": "mod", "t": "Risco moderado", "cls": "b-mod", "cor": "#F29A1F"}
    return {"k": "alto", "t": "Alto risco", "cls": "b-alto", "cor": "#E5484D"}


def _ler(nome):
    return json.loads((DADOS / f"{nome}.json").read_text(encoding="utf-8"))["rows"]


@lru_cache(maxsize=None)
def tabela(nome):
    return _ler(nome)


# ---------- modelo ONNX ----------
_sess = ort.InferenceSession(str(ONNX_PATH))
_m = onnx.load(str(ONNX_PATH))
_att = {}
for _n in _m.graph.node:
    for _a in _n.attribute:
        _att[(_n.op_type, _a.name)] = helper.get_attribute_value(_a)
OFFSET = np.array(_att[("Scaler", "offset")], dtype=float)
SCALE = np.array(_att[("Scaler", "scale")], dtype=float)
COEF = np.array(_att[("LinearClassifier", "coefficients")], dtype=float)[13:]
B = float(_att[("LinearClassifier", "intercepts")][1])


def _encode_arr(A):
    X = np.array(A, dtype=float, copy=True)
    for f, m in ENC.items():
        j = FEATS.index(f)
        col = np.rint(X[:, j]).astype(int)
        out = np.full(len(col), np.nan)
        for k, v in m.items():
            out[col == k] = v
        X[:, j] = np.where(np.isnan(out), np.vectorize(lambda c: m[min(m, key=lambda k: abs(k - c))])(col), out)
    return X


def _encode(rows):
    return _encode_arr([[float(r[f]) for f in FEATS] for r in rows])


def prever(rows):
    """Probabilidade de doença (0 a 1) dada pelo arquivo ONNX, para pacientes (lista de dicts ou DataFrame com as 13 colunas)."""
    if hasattr(rows, "columns"):
        X = _encode_arr(rows[FEATS].values)
    else:
        X = _encode(rows)
    return _sess.run(["probabilities"], {"input": X.astype(np.float32)})[0][:, 1]


def risco(v):
    """Risco em % de um paciente (dict com as 13 variáveis)."""
    return float(prever([v])[0]) * 100


def shap(v):
    """Contribuição exata (log-odds) de cada variável: coef × (valor codificado − média) × escala."""
    z = (_encode([v])[0] - OFFSET) * SCALE * COEF
    return [{"f": f, "v": v[f], "c": float(z[j])} for j, f in enumerate(FEATS)]


def valor_base():
    return 100 / (1 + np.exp(-B))


# ---------- pacientes ----------
def pacientes():
    return tabela("heart_patients")


@lru_cache(maxsize=None)
def _por_pid():
    return {r["pid"]: r for r in pacientes()}


def paciente(pid):
    return _por_pid().get(str(pid).upper())


def real(p):
    return {f: float(p[f]) for f in FEATS}


@lru_cache(maxsize=None)
def _expl():
    d = {}
    for r in tabela("heart_explanations"):
        d.setdefault(r["pid"], []).append(r)
    return d


def explicacoes(pid):
    return _expl().get(pid, [])


@lru_cache(maxsize=None)
def fator_principal():
    return {pid: max(rs, key=lambda r: abs(r["shap"])) for pid, rs in _expl().items()}


@lru_cache(maxsize=None)
def _std():
    P = pacientes()
    out = {}
    for f in ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]:
        xs = np.array([float(r[f]) for r in P])
        out[f] = xs.std() or 1.0
    return out


def similares(v, pid, n=10):
    st = _std()
    res = []
    for r in pacientes():
        if r["pid"] == pid:
            continue
        d = np.sqrt(sum(((float(r[f]) - v[f]) / st[f]) ** 2 for f in st))
        d += sum(0 if float(r[f]) == v[f] else 1 for f in ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"])
        res.append((d, r))
    return [r for _, r in sorted(res, key=lambda x: x[0])[:n]]


def calibracao(k=5):
    s = sorted(((r["p_modelo"], int(r["target"])) for r in pacientes()))
    out = []
    for i in range(k):
        g = s[i * len(s) // k:(i + 1) * len(s) // k]
        out.append({"p": float(np.mean([a for a, _ in g])), "o": float(np.mean([b for _, b in g])), "n": len(g)})
    return out


def regra_lime(r):
    import re
    t, f = str(r.get("lime_rule") or r["feature"]), r["feature"]
    m = re.match(r"^\s*\w+\s*=\s*([\d.]+)\s*$", t)
    if m and f in CAT:
        return f"{NOME[f]} = {val(f, float(m.group(1)))}"
    t = re.sub(r"\b" + f + r"\b", NOME[f], t, count=1)
    return re.sub(r"(\d+)\.(\d+)", r"\1,\2", t)


# ---------- radiografias ----------
def imagens():
    return tabela("tb_images")


def imagem(iid):
    for r in imagens():
        if r["iid"] == iid:
            return r
    return imagens()[0]


def fonte_curta(r):
    return r["fonte"].split(" (")[0]


def metrica(tab, modelo, nome):
    for r in tabela(tab):
        if r["model"] == modelo and r["metric"] == nome:
            return r["value"]
    return None


# Conferência: o SHAP exato soma a predição do ONNX
_p0 = pacientes()[0]
assert abs(100 / (1 + np.exp(-(B + sum(c["c"] for c in shap(real(_p0)))))) - risco(real(_p0))) < 1e-3
