"""Leitura dos dados pré-processados em JSON (pacientes, explicações, radiografias, métricas)."""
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

    # ---------------------------------------------------------------- radiografias
    def imagens(self):
        return self.tabela("tb_images")

    def imagem(self, iid):
        por_iid = self._cache.obter("por_iid", lambda: {r["iid"]: r for r in self.imagens()})
        return por_iid.get(iid) or self.imagens()[0]

    def imagem_por_id(self, iid):
        """Busca sem diferenciar maiúsculas; None se não existir."""
        alvo = str(iid).upper()
        return next((r for r in self.imagens() if r["iid"].upper() == alvo), None)

    @staticmethod
    def fonte_curta(r):
        return r["fonte"].split(" (")[0]

    def metrica(self, tabela, modelo, nome):
        return next((r["value"] for r in self.tabela(tabela) if r["model"] == modelo and r["metric"] == nome), None)
