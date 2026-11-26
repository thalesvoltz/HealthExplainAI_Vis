# Tuberculose com modelo PRONTO do Hugging Face (sem treino).
# Dados (2 fontes do HF, 30 imagens cada: 15 TB + 15 normais):
#   A) realsudarshan/chest-xray-tb-pneumonia, split test, arquivos rahman_* (TB Chest X-ray Database, Rahman et al.):
#      mesma origem dos dados de treino do modelo (pode haver imagens vistas no treino).
#   B) Famatsu123/montgomery-shenzhen-tuberculosis-cxr, MontgomerySet (NLM): fonte externa, com o laudo clínico
#      original de cada imagem (ClinicalReadings). Imagens reduzidas para 1024 px de largura.
# Modelo: JRLR22/rt26-models (HF), arquivo tuberculosis_densenet121.pth (DenseNet121, normal x tuberculose)
# Pré-processamento conforme o card: cinza -> 3 canais, 224x224, normalização ImageNet.
# Explicação: Grad-CAM na saída do bloco de atributos (model.features) para a classe tuberculose.
import sys, os, io, re, glob, json, base64, numpy as np, torch, torchvision
from PIL import Image
from matplotlib import cm
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, recall_score, precision_score
RAHMAN, MONT, PTH, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
CODE = open(__file__).read()
model = torchvision.models.densenet121(weights=None)
model.classifier = torch.nn.Linear(model.classifier.in_features, 2)
model.load_state_dict(torch.load(PTH, map_location="cpu", weights_only=True)["model_state_dict"])
model.eval()
tf = torchvision.transforms.Compose([torchvision.transforms.Resize((224, 224)), torchvision.transforms.ToTensor(),
                                     torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def run(img):
    x = tf(img.convert("L").convert("RGB")).unsqueeze(0)
    fm = model.features(x); fm.retain_grad()
    out = torch.nn.functional.adaptive_avg_pool2d(torch.relu(fm), 1).flatten(1)
    logits = model.classifier(out); prob = torch.softmax(logits, 1)[0, 1]
    logits[0, 1].backward()
    w = fm.grad[0].mean((1, 2)); cam = torch.relu((w[:, None, None] * fm[0]).sum(0)).detach().numpy()
    return float(prob.detach()), cam

def b64(arr):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

rows = []
def add(path, name, iid, target, fonte, url, laudo=None, sexo=None, idade=None):
    img = Image.open(path)
    prob, cam = run(img)
    g = np.array(img.convert("L").resize((256, 256)), dtype=np.float32) / 255
    camr = np.array(Image.fromarray(cam).resize((256, 256), Image.BILINEAR)); camr = camr / (camr.max() + 1e-8)
    gray = (np.stack([g] * 3, -1) * 255).astype(np.uint8)
    over = (0.55 * gray + 0.45 * cm.jet(camr)[:, :, :3] * 255).astype(np.uint8)
    yy, xx = np.unravel_index(camr.argmax(), camr.shape)
    zona = ["terço superior", "terço médio", "terço inferior"][min(2, yy * 3 // 256)]
    lado = "lado esquerdo da imagem (pulmão direito do paciente)" if xx < 128 else "lado direito da imagem (pulmão esquerdo do paciente)"
    rows.append({"iid": iid, "arquivo": name, "fonte": fonte, "label": "Tuberculose" if target else "Sem achados", "target": target,
                 "p_tb": round(prob, 4), "foco": f"{zona}, {lado}", "sex": sexo, "age": idade, "laudo": laudo,
                 "source_url": url, "img": b64(gray), "cam": b64(over)})
RS = "https://huggingface.co/datasets/realsudarshan/chest-xray-tb-pneumonia/blob/main/test/"
for path in sorted(glob.glob(f"{RAHMAN}/rahman_*.png"), key=lambda s: ("Normal" in s, int(re.findall(r"(\d+)\.png", s)[0]))):
    name = os.path.basename(path); t = int("Tuberculosis" in name); num = re.findall(r"(\d+)\.png", name)[0]
    add(path, name, ("RT" if t else "RN") + num.zfill(4), t, "Rahman (mesma origem do treino)", RS + ("TUBERCULOSIS/" if t else "NORMAL/") + name)
FM = "https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr/blob/main/MontgomerySet/CXR_png/"
for path in sorted(glob.glob(f"{MONT}/MCUCXR_*.png"), key=lambda s: (s[-5] == "0", s)):
    name = os.path.basename(path)[:-4]; t = int(name[-1])
    txt = open(path[:-4] + ".txt", encoding="utf-8", errors="ignore").read()
    sexo = re.search(r"Sex:\s*([MF])", txt); idade = re.search(r"Age:\s*0*(\d+)", txt)
    laudo = re.sub(r"Patient's (Sex|Age):[^\n]*\n?", "", txt).strip()
    add(path, name + ".png", name.replace("MCUCXR_", "MC"), t, "Montgomery (externa)", FM + name + ".png", laudo,
        sexo.group(1) if sexo else None, int(idade.group(1)) if idade else None)

metrics = [{"model": "Reportado no card (ensemble)", "metric": "AUC-ROC", "value": 0.985}, {"model": "Reportado no card (ensemble)", "metric": "Acurácia", "value": 0.978}]
roc = []
for fonte in ["Rahman (mesma origem do treino)", "Montgomery (externa)"]:
    R = [r for r in rows if r["fonte"] == fonte]
    y = np.array([r["target"] for r in R]); p = np.array([r["p_tb"] for r in R]); pred = (p >= 0.5).astype(int)
    lab = f"{fonte.split(' (')[0]} (n={len(R)})"
    metrics += [{"model": lab, "metric": k, "value": round(float(v), 4)} for k, v in
                [("AUC-ROC", roc_auc_score(y, p)), ("Acurácia", accuracy_score(y, pred)), ("Sensibilidade", recall_score(y, pred)),
                 ("Especificidade", recall_score(1 - y, 1 - pred)), ("Precisão", precision_score(y, pred, zero_division=0))]]
    fpr, tpr, _ = roc_curve(y, p)
    roc += [{"model": lab, "fpr": round(float(a), 4), "tpr": round(float(b), 4)} for a, b in zip(fpr, tpr)]
meta = [{"label": "tb_hf.py", "value": CODE, "type": "code", "lang": "python"},
        {"label": "Dados A", "value": "https://huggingface.co/datasets/realsudarshan/chest-xray-tb-pneumonia (test, rahman_*)"},
        {"label": "Dados B", "value": "https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr (MontgomerySet)"},
        {"label": "Modelo (pronto, sem treino)", "value": "https://huggingface.co/JRLR22/rt26-models (tuberculosis_densenet121.pth)"},
        {"label": "Observação", "value": "Fonte A tem a mesma origem dos dados de treino do modelo (métricas otimistas). Fonte B é externa: mostra como o modelo se comporta fora da base em que foi treinado."}]
json.dump({"rows": rows, "meta": meta}, open(f"{OUT}/tb_images.json", "w"), ensure_ascii=False, allow_nan=False)
json.dump({"rows": metrics, "meta": meta}, open(f"{OUT}/tb_metrics.json", "w"), ensure_ascii=False)
json.dump({"rows": roc, "meta": meta}, open(f"{OUT}/tb_roc.json", "w"), ensure_ascii=False)
print(metrics); print([(r["iid"], r["p_tb"]) for r in rows])
