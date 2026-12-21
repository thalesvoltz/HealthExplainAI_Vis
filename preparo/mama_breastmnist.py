# Câncer de mama em ultrassonografia com BreastMNIST (MedMNIST v2) e modelo PRONTO (sem treino).
# Dados: Yang et al., "MedMNIST v2", Scientific Data, 2023. Origem: Al-Dhabyani et al., Data in Brief, 2020.
#   Divisão oficial: 546 treino, 78 validação, 156 teste. No MedMNIST, 0 = maligno e 1 = normal ou benigno.
#   Aqui o alvo é invertido (target 1 = maligno), e p é a probabilidade de maligno.
# Modelo: DenseNet121 de Doerrich (xAILab Bamberg), treinada no BreastMNIST a 224 px, licença MIT.
#   https://huggingface.co/sdoerrich97/colorist_densenet121_breastmnist_s71397589 (seed do exemplo oficial do autor)
#   Pré-processamento do config.json do autor: cinza -> 3 canais, normalização média 0,3277 e desvio 0,2194.
#   Conferência: a acurácia balanceada no teste reproduz o valor informado pelo autor (0,8045).
# Explicações (só nas 156 imagens de teste), calculadas e desenhadas com as bibliotecas oficiais, sem desenho próprio:
#   Grad-CAM: pytorch-grad-cam (Gildenblat), GradCAM no último bloco de model.features, para a classe prevista,
#     figura de show_cam_on_image.
#   SHAP: shap.Explainer com o masker de imagem (blur), na probabilidade de maligno, figura de shap.image_plot.
#   LIME: lime_image com superpixels SLIC (SegmentationAlgorithm do próprio LIME), para a classe prevista,
#     figura de get_image_and_mask (verde apoia e vermelho contraria) com mark_boundaries.
# Saída: data/mama_images.json e data/mama_info.json. O app só lê esses arquivos (não usa torch).
# Uso (offline, só CPU, ~3 h): python preparo/mama_breastmnist.py [n_imagens]
# Requisitos só do preparo: preparo/requirements-preparo.txt
import sys, io, json, time, base64, warnings, numpy as np, torch, timm, shap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from skimage.segmentation import mark_boundaries
from lime import lime_image
from lime.wrappers.scikit_image import SegmentationAlgorithm
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from medmnist import BreastMNIST
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")
N = int(sys.argv[1]) if len(sys.argv) > 1 else None
OUT, LADO = "data", 224
REPO, SEED = "sdoerrich97/colorist_densenet121_breastmnist_s71397589", 71397589
MEDIA, DESVIO = 0.3277, 0.2194
N_SEG, AMOSTRAS_LIME, AVALIACOES_SHAP = 35, 150, 500
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)

model = timm.create_model("densenet121", pretrained=False, num_classes=2)
model.load_state_dict(load_file(hf_hub_download(REPO, "model.safetensors")))
model = model.eval().to(memory_format=torch.channels_last)

def tensor(imgs):
    """imgs: (n, H, W) em 0..1 -> tensor normalizado (n, 3, H, W)."""
    x = (torch.as_tensor(np.asarray(imgs), dtype=torch.float32) - MEDIA) / DESVIO
    return x[:, None].repeat(1, 3, 1, 1).contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def prob_maligno(imgs, lote=32):
    """Probabilidade de maligno (classe 0 do MedMNIST) para imagens (n, H, W) em 0..1."""
    return np.concatenate([torch.softmax(model(tensor(imgs[i:i + lote])), 1)[:, 0].numpy() for i in range(0, len(imgs), lote)])

teste = BreastMNIST(split="test", size=LADO, download=True)
imgs = teste.imgs.astype(np.float32) / 255
alvo = 1 - teste.labels.ravel()  # 1 = maligno
if N: imgs, alvo = imgs[:N], alvo[:N]
p = prob_maligno(imgs)
print(f"{len(imgs)} imagens, {alvo.sum()} malignas. Acurácia balanceada (corte 50%): {balanced_accuracy_score(alvo, p >= 0.5):.4f}", flush=True)

# ---- Grad-CAM (pytorch-grad-cam)
cam_ex = GradCAM(model=model, target_layers=[model.features[-1]])
def explica_gradcam(img, classe):
    return cam_ex(input_tensor=tensor(img[None]), targets=[ClassifierOutputTarget(classe)])[0]

# ---- SHAP (Partition explainer com masker de imagem)
def f_shap(lote):
    pm = prob_maligno(np.asarray(lote)[..., 0])
    return np.stack([1 - pm, pm], 1)  # colunas: 0 = benigno ou normal, 1 = maligno
shap_ex = shap.Explainer(f_shap, shap.maskers.Image("blur(128,128)", (LADO, LADO, 3)), output_names=["Benigno ou normal", "Maligno"])
def explica_shap(rgb):
    return shap_ex(rgb[None], max_evals=AVALIACOES_SHAP, batch_size=50, outputs=[1], silent=True)

# ---- LIME (superpixels SLIC)
lime_ex = lime_image.LimeImageExplainer(random_state=0)
seg_fn = SegmentationAlgorithm("slic", n_segments=N_SEG, compactness=0.08, channel_axis=-1, convert2lab=False, start_label=0)
def explica_lime(rgb, classe):
    return lime_ex.explain_instance(rgb, f_shap, labels=(classe,), hide_color=MEDIA, num_samples=AMOSTRAS_LIME,
                                    segmentation_fn=seg_fn, num_features=N_SEG, batch_size=50, random_seed=0)

# ---- figuras e região
def b64(arr):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

def b64_fig():
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=110, bbox_inches="tight"); plt.close("all")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def regiao(mascara):
    yy, xx = [float(v.mean()) for v in np.nonzero(mascara)]
    v = ["parte superior", "parte central", "parte inferior"][min(2, int(yy * 3 // LADO))]
    h = ["à esquerda", "ao centro", "à direita"][min(2, int(xx * 3 // LADO))]
    return f"{v} da imagem, {h}"

def maior_regiao(m):
    rot, n = ndimage.label(m)
    if not n:
        return m
    return rot == 1 + int(np.argmax(ndimage.sum(np.ones_like(m, float), rot, range(1, n + 1))))

rows, t0 = [], time.time()
for i, img in enumerate(imgs):
    classe = 0 if p[i] >= 0.5 else 1      # índice no modelo: 0 = maligno, 1 = benigno
    classe_xai = 1 - classe               # índice nas colunas de f_shap: 0 = benigno, 1 = maligno
    rgb = np.stack([img] * 3, -1)
    # Grad-CAM
    cam = explica_gradcam(img, classe)
    cam_img = show_cam_on_image(rgb, cam, use_rgb=True)
    # SHAP
    sv = explica_shap(rgb)
    with plt.rc_context({"font.size": 7}):  # fonte menor para a régua e os números
        shap.image_plot(sv, aspect=0.1, show=False)  # aspect menor deixa a barra de cores mais fina
    shap_img = b64_fig()
    v = sv.values[0, ..., 0].sum(-1)      # contribuição por pixel para a probabilidade de maligno
    pos = v > 0
    forte = ndimage.gaussian_filter(np.where(pos, v, 0), 4)
    # LIME
    e = explica_lime(rgb, classe_xai)
    temp, mask = e.get_image_and_mask(classe_xai, positive_only=False, num_features=5, hide_rest=False)
    lime_img = (mark_boundaries(temp, mask) * 255).astype(np.uint8)
    pesos = dict(e.local_exp[classe_xai])
    top = sorted(pesos, key=lambda s: -abs(pesos[s]))[:5]
    apoia = [s for s in top if pesos[s] > 0]
    rows.append({"iid": f"MA{i + 1:03d}", "indice_teste": i, "target": int(alvo[i]),
                 "label": "Maligno" if alvo[i] else "Benigno ou normal", "p": round(float(p[i]), 4),
                 "foco": regiao(maior_regiao(cam >= 0.7 * cam.max())) if cam.max() > 0 else None,
                 "foco_shap": regiao(maior_regiao(forte >= 0.7 * forte.max())) if forte.max() > 0 else None,
                 "shap_pos": round(float(v[pos].sum()), 4), "shap_neg": round(float(v[~pos].sum()), 4),
                 "foco_lime": regiao(np.isin(e.segments, apoia)) if apoia else None,
                 "n_lime": len(apoia), "n_lime_contra": len(top) - len(apoia), "n_seg": int(e.segments.max() + 1),
                 "img": b64((rgb * 255).astype(np.uint8)), "cam": b64(cam_img), "shap": shap_img, "lime": b64(lime_img)})
    if (i + 1) % 10 == 0 or i == 0:
        print(f"  {i + 1}/{len(imgs)}  ({(time.time() - t0) / (i + 1):.0f} s por imagem)", flush=True)

info = {"modelo": "DenseNet121 (Doerrich, colorist, seed 71397589)", "url_modelo": f"https://huggingface.co/{REPO}",
        "dados": "BreastMNIST (MedMNIST v2, Yang et al., 2023), a partir de Al-Dhabyani et al. (2020)", "url_dados": "https://medmnist.com/",
        "n": {"treino": 546, "validacao": 78, "teste": len(imgs)}, "malignas_teste": int(alvo.sum()), "tamanho": LADO,
        "acuracia_balanceada_autor": 0.8045, "superpixels": N_SEG, "amostras_lime": AMOSTRAS_LIME, "avaliacoes_shap": AVALIACOES_SHAP, "codigo": open(__file__, encoding="utf-8").read()}
json.dump({"rows": rows}, open(f"{OUT}/mama_images.json", "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
json.dump(info, open(f"{OUT}/mama_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", flush=True)
