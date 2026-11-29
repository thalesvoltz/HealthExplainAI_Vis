"""Explicações SHAP (summary, force e dependence plot) e a árvore ilustrativa do Random Forest."""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.tree import plot_tree

from hev.dominio import variaveis as V
from hev.dominio.formatacao import Formatador as fmt
from hev.util.cache import CacheCalculo


class ServicoShap:
    """Calcula e desenha as explicações SHAP. Tudo é guardado em cache; os valores da base inteira, também em disco."""

    VERSAO_CACHE = "v3"  # v3: SHAP da base por validação cruzada (cada paciente explicado pelo modelo que não o viu)
    VARIAVEIS = V.FEATS

    def __init__(self, registro, render, dir_cache, figuras):
        self._registro = registro
        self._render = render
        self._figuras = figuras
        self._dir_cache = Path(dir_cache)
        self._cache = CacheCalculo()
        self._locais = CacheCalculo(maximo=512)
        self._imagens = CacheCalculo(maximo=256)
        self.nomes = [V.NOME[f] for f in V.FEATS]

    # ---------------------------------------------------------------- cálculo
    def _explicador(self, m):
        def criar():
            X = self._registro.base().X
            fundo = shap.sample(X, 20, random_state=self._registro.SEED)
            return self._registro.instancia(m).explicador_shap(fundo)  # cada modelo sabe qual explicador usar
        return self._cache.obter(("explicador", m), criar)

    def _calcular(self, m, df):
        """Valores SHAP (n × 13) da classe 'com doença' e o valor base."""
        ex = self._explicador(m)
        e = ex(df[V.FEATS], silent=True) if isinstance(ex, shap.PermutationExplainer) else ex(df[V.FEATS])
        valores, base = np.asarray(e.values), np.asarray(e.base_values)
        if valores.ndim == 3:  # saída por classe
            valores = valores[:, :, 1]
            if base.ndim >= 1 and base.shape[-1] == 2:
                base = base[..., 1]
        return valores, float(base.reshape(-1)[0])

    def _explicacao(self, valores, base, dados):
        base = np.broadcast_to(np.asarray(base, dtype=float), (len(valores),)).copy()
        return shap.Explanation(valores, base_values=base, data=dados, feature_names=self.nomes)

    def _calcular_base(self, m, X):
        """SHAP de cada paciente da base pelo modelo da dobra dele (o mesmo usado na tela do paciente)."""
        dobras = self._registro.instancia(m).dobras
        if dobras is None:
            valores, base = self._calcular(m, X)
            return valores, np.full(len(X), base)
        valores, bases = np.zeros(X.shape), np.zeros(len(X))
        for k in np.unique(dobras):
            idx = np.where(dobras == k)[0]
            valores[idx], bases[idx] = self._calcular(f"{m}#{int(k)}", X.iloc[idx])
        return valores, bases

    def valores_base(self, m):
        """Explanation da base inteira (por validação cruzada); calculada uma vez e guardada em data/shap_cache."""
        m = self._registro.raiz(m)

        def calcular():
            X = self._registro.base().X
            arq = self._dir_cache / f"classif_{m}_{self.VERSAO_CACHE}.npz"
            try:
                with np.load(arq) as z:
                    valores, base = z["valores"], z["base"]
                if valores.shape != X.shape:
                    raise ValueError("cache desatualizado")
            except (OSError, KeyError, ValueError):
                valores, base = self._calcular_base(m, X)
                try:
                    self._dir_cache.mkdir(parents=True, exist_ok=True)
                    np.savez(arq, valores=valores, base=base)
                except OSError as exc:
                    print("Aviso: não foi possível gravar o cache SHAP:", exc)
            return self._explicacao(valores, base, X.values)
        return self._cache.obter(("base", m), calcular)

    def local(self, m, cenario):
        """(valores, base) SHAP de um cenário. `cenario` é uma tupla ordenada de (variável, valor)."""
        m = self._registro.valida(m)
        return self._locais.obter((m, cenario), lambda: self._calcular(m, pd.DataFrame([dict(cenario)])))

    # ---------------------------------------------------------------- resumos em texto
    def fatores(self, m, cenario):
        """Três maiores efeitos positivos e negativos: listas de (nome, valor formatado, efeito)."""
        v = dict(cenario)
        efeitos = self.local(m, cenario)[0][0]
        ordem = np.argsort(np.abs(efeitos))[::-1]
        item = lambda j: (V.NOME[V.FEATS[j]], fmt.val(V.FEATS[j], v[V.FEATS[j]]), float(efeitos[j]))
        positivos = [item(j) for j in ordem if efeitos[j] > 0][:3]
        negativos = [item(j) for j in ordem if efeitos[j] < 0][:3]
        return positivos, negativos

    def interpretacao(self, m, cenario, vis="summary", feat=None):
        positivos, negativos = self.fatores(m, cenario)

        def lista(fatores):
            itens = [f"{nome} ({valor})" for nome, valor, _ in fatores]
            return "".join(itens) if len(itens) < 2 else f"{', '.join(itens[:-1])} e {itens[-1]}"

        texto = ""
        if positivos:
            texto += f"Os fatores que mais aumentaram o risco foram {lista(positivos)}. "
        if negativos:
            texto += f"Os fatores que mais reduziram o risco foram {lista(negativos)}. "
        if vis == "dep" and feat in V.FEATS:
            efeito = self.local(m, cenario)[0][0][V.FEATS.index(feat)]
            texto += f"Nesta visualização, o valor atual de {V.NOME[feat]} {'aumenta' if efeito > 0 else 'reduz'} a previsão deste paciente."
        return texto

    def peso_medio(self, m):
        """Média do |SHAP| de cada variável na base."""
        e = self.valores_base(m)
        return dict(zip(V.FEATS, np.abs(e.values).mean(axis=0)))

    def fator_principal(self, m):
        """Para cada paciente, a variável de maior |SHAP|."""
        m = self._registro.raiz(m)

        def calcular():
            e = self.valores_base(m)
            idx = np.argmax(np.abs(e.values), axis=1)
            return {pid: V.FEATS[int(j)] for pid, j in zip(self._registro.base().pids, idx)}
        return self._cache.obter(("principal", m), calcular)

    # ---------------------------------------------------------------- gráficos
    def summary(self, m):
        m = self._registro.raiz(m)

        def desenhar():
            e = self.valores_base(m)
            with self._render.trava:
                plt.figure(figsize=(8.6, 4.6))
                shap.plots.beeswarm(e, max_display=len(e.feature_names), show=False, plot_size=(8.6, 4.6))
                plt.ylabel("")
                plt.xlabel("")
                return self._render.png()
        return self._imagens.obter(("summary", m), desenhar)

    def importancia(self, m):
        """Gráfico de barras padrão da biblioteca SHAP (shap.plots.bar): média do |SHAP| de cada variável na base."""
        m = self._registro.raiz(m)

        def desenhar():
            e = self.valores_base(m)
            with self._render.trava:
                plt.figure(figsize=(7.2, 5.2))
                shap.plots.bar(e, max_display=len(e.feature_names), show=False)
                fig = plt.gcf()
                fig.set_size_inches(7.2, 5.2)
                plt.xlabel("Média do |SHAP| (impacto médio no risco previsto)")
                return self._render.png(fig)
        return self._imagens.obter(("importancia", m), desenhar)

    def dependence(self, m, feat):
        m = self._registro.raiz(m)
        feat = feat if feat in V.FEATS else "oldpeak"

        def desenhar():
            e = self.valores_base(m)
            j = V.FEATS.index(feat)
            with self._render.trava:
                fig, ax = plt.subplots(figsize=(6.4, 4.2))
                shap.plots.scatter(e[:, j], color=e, ax=ax, show=False)
                ax.set_ylabel(f"SHAP de {V.NOME[feat]}")
                return self._render.png(fig)
        return self._imagens.obter(("dep", m, feat), desenhar)

    def force(self, m, cenario):
        """Force plot em Plotly com os valores da biblioteca SHAP (o desenho do SHAP em matplotlib levava ~1,8 s)."""
        m = self._registro.valida(m)

        def desenhar():
            v = dict(cenario)
            valores, base = self.local(m, cenario)
            itens = [(V.NOME[f], fmt.val(f, v[f]), float(valores[0][j])) for j, f in enumerate(V.FEATS)]
            return self._figuras.force(base, itens)
        return self._imagens.obter(("force", m, cenario), desenhar)

    @staticmethod
    def _condicao(f, limiar, esquerda):
        """Texto da divisão de um nó: o ramo da esquerda é 'valor <= limiar'. Usa a lista mais curta ('X' ou 'não X')."""
        if f in V.CAT:
            sim = [t for k, t in V.CAT[f].items() if (k <= limiar) == esquerda]
            nao = [t for k, t in V.CAT[f].items() if (k <= limiar) != esquerda]
            if len(sim) > len(nao):
                return f"{V.NOME[f]}: não {' nem '.join(nao)}"
            return f"{V.NOME[f]}: {' ou '.join(sim)}"
        sinal = "≤" if esquerda else ">"
        casas = 1 if f == "oldpeak" else 0
        return f"{V.NOME[f]} {sinal} {fmt.nf(limiar, casas)}{V.UN.get(f, '')}"

    def arvore(self, m, cenario):
        """Uma árvore do modelo com o caminho deste paciente destacado até a folha (o resultado desta árvore).

        Devolve (png, resumo), com resumo = {"p_folha": % de doença na folha, "passos": [condições do caminho]}.
        """
        m = self._registro.valida(m)

        def desenhar():
            arv = self._registro.instancia(m).arvore_exemplo()
            t = arv.tree_
            v = dict(cenario)
            x = np.array([[v[f] for f in V.FEATS]], dtype=np.float32)
            caminho = set(arv.decision_path(x).indices.tolist())
            folha = int(arv.apply(x)[0])
            prop = t.value[:, 0, :] / t.value[:, 0, :].sum(axis=1, keepdims=True)  # proporção sem/com doença por nó

            # Rótulos curtos: nós internos mostram a pergunta; folhas, o resultado.
            rotulos, passos = {}, []
            for no in range(t.node_count):
                if t.children_left[no] == -1:
                    rotulos[no] = f"{100 * prop[no, 1]:.0f}% com\ndoença"
                else:
                    f = V.FEATS[t.feature[no]]
                    texto = self._condicao(f, t.threshold[no], True).replace(": ", ":\n", 1).replace(" ≤ ", "\n≤ ", 1)
                    rotulos[no] = "\n".join(textwrap.fill(linha, 20) for linha in texto.split("\n"))
                    if no in caminho:
                        vai_esq = t.children_left[no] in caminho
                        passos.append(f"{self._condicao(f, t.threshold[no], vai_esq)} (paciente: {fmt.val(f, v[f])})")

            with self._render.trava:
                largura = max(16, 0.95 * arv.get_n_leaves())
                fig, ax = plt.subplots(figsize=(largura, 7.5))
                anotacoes = plot_tree(arv, feature_names=self.nomes, class_names=["Sem doença", "Com doença"], filled=True, rounded=True,
                                      proportion=True, impurity=False, fontsize=8, ax=ax)
                # plot_tree desenha os nós em pré-ordem, a mesma ordem dos ids do scikit-learn; o resto são os rótulos True/False.
                nos = [a for a in anotacoes if a.get_bbox_patch() is not None][:t.node_count]
                for no, a in enumerate(nos):
                    a.set_text(rotulos[no])
                    caixa, seta = a.get_bbox_patch(), a.arrow_patch
                    if no in caminho:
                        caixa.set_edgecolor("#111827")
                        caixa.set_linewidth(3.2 if no == folha else 2.2)
                        a.set_fontweight("bold")
                        if seta is not None:
                            seta.set_color("#111827")
                            seta.set_linewidth(2.4)
                    else:
                        caixa.set_alpha(0.28)
                        a.set_alpha(0.45)
                        if seta is not None:
                            seta.set_alpha(0.25)
                for a in ax.texts:  # os rótulos True/False do primeiro ramo
                    if a.get_text().strip() in ("True", "False"):
                        a.set_text("")
                # No caminho do paciente, escreve a resposta à pergunta de cada nó: sim (esquerda) ou não (direita).
                for no in caminho:
                    if t.children_left[no] == -1:
                        continue
                    filho = t.children_left[no] if t.children_left[no] in caminho else t.children_right[no]
                    (x0, y0), (x1, y1) = nos[no].get_position(), nos[filho].get_position()
                    ax.annotate("sim" if filho == t.children_left[no] else "não", xy=((x0 + x1) / 2, (y0 + y1) / 2), xycoords="axes fraction",
                                ha="center", va="center", fontsize=10, fontweight="bold", color="#111827",
                                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
                # Posição do nó em fração dos eixos (é como o plot_tree posiciona as caixas).
                ax.annotate(f"Resultado desta árvore:\n{100 * prop[folha, 1]:.0f}% com doença", xy=nos[folha].get_position(),
                            xycoords="axes fraction", xytext=(0, -40), textcoords="offset points", ha="center", va="top", fontsize=10, fontweight="bold",
                            color="#111827", bbox=dict(boxstyle="round,pad=0.4", fc="#FEF3C7", ec="#111827", lw=1.5))
                ax.set_title(f"Caminho do Paciente numa das Árvores do {self._registro.nome(m)} (em Destaque)", fontsize=13)
                png = self._render.png(fig)
            return png, {"p_folha": float(100 * prop[folha, 1]), "passos": passos}
        return self._imagens.obter(("arvore", m, cenario), desenhar)
