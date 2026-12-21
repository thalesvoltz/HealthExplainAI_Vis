"""Leitura dos dados pré-processados em JSON (pacientes, explicações, exames de imagem, métricas)."""
import json
import re
from pathlib import Path

import numpy as np

from hev.dominio import variaveis as V
from hev.dominio.formatacao import Formatador as fmt
from hev.util.cache import CacheCalculo


class RepositorioDados:
    """Acesso somente leitura aos arquivos de `data/`. Cada arquivo é lido uma vez."""

    def __init__(self, dir_dados):
        self._dir = Path(dir_dados)
        self._cache = CacheCalculo()

    def tabela(self, nome):
        return self._cache.obter(("tabela", nome), lambda: json.loads((self._dir / f"{nome}.json").read_text(encoding="utf-8"))["rows"])

    # ---------------------------------------------------------------- pacientes
    def pacientes(self):
        return self.tabela("heart_patients")

    def paciente(self, pid):
        por_pid = self._cache.obter("por_pid", lambda: {r["pid"]: r for r in self.pacientes()})
        return por_pid.get(str(pid).upper()) if pid else None

    def paciente_ou_primeiro(self, pid):
        return self.paciente(pid) or self.pacientes()[0]

    @staticmethod
    def valores(p):
        """As 13 variáveis de um paciente como floats."""
        return {f: float(p[f]) for f in V.FEATS}

    def explicacoes(self, pid):
        """SHAP e LIME pré-calculados (pelo script de preparo) para um paciente."""
        def agrupar():
            out = {}
            for r in self.tabela("heart_explanations"):
                out.setdefault(r["pid"], []).append(r)
            return out
        return self._cache.obter("explicacoes", agrupar).get(pid, [])

    def similares(self, v, pid, n=10):
        def desvios():
            P = self.pacientes()
            return {f: (np.array([float(r[f]) for r in P]).std() or 1.0) for f in ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]}
        st = self._cache.obter("desvios", desvios)
        res = []
        for r in self.pacientes():
            if r["pid"] == pid:
                continue
            dist = np.sqrt(sum(((float(r[f]) - v[f]) / st[f]) ** 2 for f in st))
            dist += sum(0 if float(r[f]) == v[f] else 1 for f in ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"])
            res.append((dist, r))
        return [r for _, r in sorted(res, key=lambda x: x[0])[:n]]

    def calibracao(self, k=5):
        s = sorted((r["p_modelo"], int(r["target"])) for r in self.pacientes())
        out = []
        for i in range(k):
            g = s[i * len(s) // k:(i + 1) * len(s) // k]
            out.append({"p": float(np.mean([a for a, _ in g])), "o": float(np.mean([b for _, b in g])), "n": len(g)})
        return out

    @staticmethod
    def regra_lime(r):
        t, f = str(r.get("lime_rule") or r["feature"]), r["feature"]
        m = re.match(r"^\s*\w+\s*=\s*([\d.]+)\s*$", t)
        if m and f in V.CAT:
            return f"{V.NOME[f]} = {fmt.val(f, float(m.group(1)))}"
        t = re.sub(r"\b" + f + r"\b", V.NOME[f], t, count=1)
        return re.sub(r"(\d+)\.(\d+)", r"\1,\2", t)

    # ---------------------------------------------------------------- exames de imagem
    def imagens(self):
        """As 156 ultrassonografias de teste do BreastMNIST, com probabilidade de maligno (p) e os mapas Grad-CAM, SHAP e LIME."""
        return self.tabela("mama_images")

    def info_rx(self):
        """Origem do modelo pronto e dos dados de imagem, tamanhos dos conjuntos e parâmetros das explicações."""
        return self._cache.obter("info_rx", lambda: json.loads((self._dir / "mama_info.json").read_text(encoding="utf-8")))

    def imagem(self, iid):
        por_iid = self._cache.obter("por_iid", lambda: {r["iid"]: r for r in self.imagens()})
        return por_iid.get(iid) or self.imagens()[0]

    def imagem_por_id(self, iid):
        """Busca sem diferenciar maiúsculas; None se não existir."""
        alvo = str(iid).upper()
        return next((r for r in self.imagens() if r["iid"].upper() == alvo), None)

    ROTULOS_RX = ("Benigno ou normal", "Maligno")

    def confusao_rx(self, corte=0.5):
        """Matriz de confusão no teste (linhas real/previsto/n, no formato de Componentes.matriz_confusao)."""
        R = self.ROTULOS_RX
        return [{"real": real, "previsto": prev, "n": sum(1 for x in self.imagens() if int(x["target"]) == i and (x["p"] >= corte) == bool(j))}
                for i, real in enumerate(R) for j, prev in enumerate(R)]

    def metricas_rx(self, corte=0.5):
        """Acurácia, Precisão, Recall, F1 Score e AUC-ROC da DenseNet121 nas imagens de teste."""
        def calcula():
            from sklearn.metrics import roc_auc_score
            y = np.array([int(x["target"]) for x in self.imagens()])
            p = np.array([x["p"] for x in self.imagens()])
            yh = (p >= corte).astype(int)
            vp, fp, fn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
            prec, rec = vp / (vp + fp) if vp + fp else 0.0, vp / (vp + fn) if vp + fn else 0.0
            return {"n": len(y), "acc": float((yh == y).mean()), "prec": prec, "sens": rec,
                    "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "auc": float(roc_auc_score(y, p))}
        return self._cache.obter(f"metricas_rx_{corte}", calcula)

    def roc_rx(self):
        """Pontos da curva ROC no teste (fpr, tpr)."""
        def calcula():
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve([int(x["target"]) for x in self.imagens()], [x["p"] for x in self.imagens()])
            return [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr, tpr)]
        return self._cache.obter("roc_rx", calcula)

    def metrica(self, tabela, modelo, nome):
        return next((r["value"] for r in self.tabela(tabela) if r["model"] == modelo and r["metric"] == nome), None)
