# Cardiologia com modelo PRONTO do Hugging Face (sem treino).
# Dados:  xaitalk/heart-disease-cleveland (HF) — UCI Heart Disease, Cleveland, 303 pacientes, códigos originais da UCI
# Modelo: saiyko/heart-disease-onnx (HF) — Pipeline(StandardScaler -> LogisticRegression), formato ONNX
# Este script só EXECUTA o modelo (inferência) e calcula as explicações SHAP e LIME e as métricas.
import sys, json, numpy as np, pandas as pd, onnx, onnxruntime as ort, warnings
from onnx import helper
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from lime.lime_tabular import LimeTabularExplainer
warnings.filterwarnings("ignore")
CSV, ONNX_PATH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CODE = open(__file__).read()
FEATS = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]
raw = pd.read_csv(CSV, header=None, names=FEATS + ["num"])
raw.insert(0, "pid", [f"P{i+1:03d}" for i in range(len(raw))])
n_missing = int(raw.isna().any(axis=1).sum())
df = raw.dropna().reset_index(drop=True)
df["target"] = (df["num"] > 0).astype(int)

# Codificação esperada pelo modelo (card do saiyko): conversão dos códigos UCI originais
ENC = {"cp": {1: 3, 2: 1, 3: 2, 4: 0}, "restecg": {0: 1, 1: 2, 2: 0}, "slope": {1: 2, 2: 1, 3: 0}, "thal": {3: 2, 6: 1, 7: 3}}
def encode(X):
    X = pd.DataFrame(X, columns=FEATS).astype(float).copy()
    for f, m in ENC.items(): X[f] = X[f].map(lambda v: m[int(round(v))])
    return X.values.astype(np.float32)

sess = ort.InferenceSession(ONNX_PATH)
def predict(X):
    return sess.run(["probabilities"], {"input": encode(X)})[0]
p = predict(df[FEATS].values)[:, 1]

# Parâmetros do próprio arquivo ONNX (não reestimados): Scaler + LinearClassifier
m = onnx.load(ONNX_PATH); att = {}
for n in m.graph.node:
    for a in n.attribute: att[(n.op_type, a.name)] = helper.get_attribute_value(a)
offset = np.array(att[("Scaler", "offset")]); scale = np.array(att[("Scaler", "scale")])
coef = np.array(att[("LinearClassifier", "coefficients")])[13:]; b = float(att[("LinearClassifier", "intercepts")][1])
Z = (encode(df[FEATS].values) - offset) * scale
contrib = Z * coef  # SHAP exato de modelo linear (referência = média de treino gravada no Scaler)
assert np.allclose(1 / (1 + np.exp(-(b + contrib.sum(1)))), p, atol=1e-4)

lime_ex = LimeTabularExplainer(df[FEATS].values.astype(float), feature_names=FEATS, class_names=["sem", "com"],
    categorical_features=[FEATS.index(f) for f in ["sex","cp","fbs","restecg","exang","slope","ca","thal"]],
    discretize_continuous=True, random_state=42)
expl = []
for i in range(len(df)):
    e = lime_ex.explain_instance(df[FEATS].values[i].astype(float), predict, num_features=13, num_samples=1500)
    w = {FEATS[k]: v for k, v in e.as_map()[1]}
    rules = {FEATS[k]: r for (r, _), (k, _) in zip(e.as_list(), e.as_map()[1])}
    for j, f in enumerate(FEATS):
        expl.append({"pid": df.pid[i], "feature": f, "shap": round(float(contrib[i, j]), 4), "lime": round(float(w.get(f, 0)), 4), "lime_rule": rules.get(f, "")})

y = df.target.values; pred = (p >= 0.5).astype(int)
M_CARD, M_BASE = "Reportado no card (teste, n=89)", f"Nesta base (n={len(df)})"
metrics = [{"model": M_CARD, "metric": k, "value": v} for k, v in
           [("AUC-ROC", 0.9309), ("Acurácia", 0.8876), ("Precisão", 0.9697), ("Sensibilidade", 0.7805), ("Especificidade", 0.9792), ("F1", 0.8649)]]
metrics += [{"model": M_BASE, "metric": k, "value": round(float(v), 4)} for k, v in
            [("AUC-ROC", roc_auc_score(y, p)), ("Acurácia", accuracy_score(y, pred)), ("Precisão", precision_score(y, pred)),
             ("Sensibilidade", recall_score(y, pred)), ("Especificidade", recall_score(1 - y, 1 - pred)), ("F1", f1_score(y, pred))]]
fpr, tpr, _ = roc_curve(y, p)
roc = [{"model": M_BASE, "fpr": round(float(a), 4), "tpr": round(float(c), 4)} for a, c in zip(fpr, tpr)]
cm = confusion_matrix(y, pred)
conf = [{"model": M_BASE, "real": r, "previsto": q, "n": int(cm[i, j])} for i, r in enumerate(["Sem doença", "Com doença"]) for j, q in enumerate(["Sem doença", "Com doença"])]

model = [{"feature": "", "coef": b, "offset": 0.0, "scale": 1.0, "enc": ""}]
for j, f in enumerate(FEATS):
    model.append({"feature": f, "coef": round(float(coef[j]), 6), "offset": round(float(offset[j]), 6), "scale": round(float(scale[j]), 6),
                  "enc": json.dumps({str(k): v for k, v in ENC[f].items()}) if f in ENC else ""})
pts = df[["pid"] + FEATS + ["num", "target"]].copy(); pts["p_modelo"] = np.round(p, 4)

meta = lambda extra=[]: [{"label": "heart_hf.py", "value": CODE, "type": "code", "lang": "python"},
    {"label": "Dados", "value": "https://huggingface.co/datasets/xaitalk/heart-disease-cleveland"},
    {"label": "Modelo (pronto, sem treino)", "value": "https://huggingface.co/saiyko/heart-disease-onnx (model.onnx)"},
    {"label": "Pacientes removidos por valor ausente (ca/thal)", "value": str(n_missing)}] + extra
def dump(name, rows, extra=[]):
    json.dump({"rows": rows, "meta": meta(extra)}, open(f"{OUT}/{name}.json", "w"), ensure_ascii=False, allow_nan=False)
dump("heart_patients", json.loads(pts.to_json(orient="records")))
dump("heart_model", model)
dump("heart_explanations", expl)
dump("heart_metrics", metrics, [{"label": "Observação", "value": "As métricas 'nesta base' incluem pacientes que o autor usou no treino (70%); as do card são do teste separado pelo autor."}])
dump("heart_roc", roc); dump("heart_confusion", conf)
print(pd.DataFrame(metrics).pivot(index="metric", columns="model", values="value")); print(len(df), "pacientes")
