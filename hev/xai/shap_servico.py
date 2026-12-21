"""Explicações SHAP (locais: force, bar e waterfall plot; global: summary plot) e a árvore ilustrativa do Random Forest."""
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

    VERSAO_CACHE = "v4"  # v4: o nome do arquivo leva a configuração da calibragem (variáveis, dobras, hiperparâmetros)

    def __init__(self, registro, render, dir_cache):
        self._registro = registro
        self._render = render
        self._dir_cache = Path(dir_cache)
        self._cache = CacheCalculo(maximo=64)
        self._locais = CacheCalculo(maximo=512)
        self._imagens = CacheCalculo(maximo=256)

    # As variáveis dependem da calibragem; as chaves de cache levam a versão da configuração (registro.versao).
    def _variaveis(self, m):
        return self._registro.instancia(m).variaveis

    def _nomes(self, m):
        return [V.NOME[f] for f in self._variaveis(m)]

    # ---------------------------------------------------------------- cálculo
    def _explicador(self, m):
        def criar():
            X = self._registro.base().X[self._variaveis(m)]
            fundo = shap.sample(X, 20, random_state=self._registro.SEED)
            return self._registro.instancia(m).explicador_shap(fundo)  # cada modelo sabe qual explicador usar
        return self._cache.obter(("explicador", self._registro.versao, m), criar)

    def _calcular(self, m, df):
        """Valores SHAP (n × variáveis do modelo) da classe 'com doença' e o valor base."""
        ex = self._explicador(m)
        df = df[self._variaveis(m)]
        if isinstance(ex, shap.PermutationExplainer):
            # 18 permutações por paciente: com as 13 variáveis é o mesmo que o padrão da biblioteca (500 avaliações);
            # com menos variáveis, o padrão faria muito mais permutações sem necessidade (e levaria quase um minuto).
            e = ex(df, max_evals=min(500, 18 * (2 * df.shape[1] + 1)), silent=True)
        else:
            e = ex(df)
        valores, base = np.asarray(e.values), np.asarray(e.base_values)
        if valores.ndim == 3:  # saída por classe
            valores = valores[:, :, 1]
            if base.ndim >= 1 and base.shape[-1] == 2:
                base = base[..., 1]
        return valores, float(base.reshape(-1)[0])

    def _explicacao(self, m, valores, base, dados):
        base = np.broadcast_to(np.asarray(base, dtype=float), (len(valores),)).copy()
        return shap.Explanation(valores, base_values=base, data=dados, feature_names=self._nomes(m))

    def _calcular_base(self, m, X):
        """SHAP de cada paciente da base pelo modelo da dobra dele (o mesmo usado na tela do paciente)."""
        dobras = self._registro.instancia(m).dobras
        if dobras is None:
            valores, base = self._calcular(m, X)
            return valores, np.full(len(X), base)
        valores, bases = np.zeros((len(X), len(self._variaveis(m)))), np.zeros(len(X))
        for k in np.unique(dobras):
            idx = np.where(dobras == k)[0]
            valores[idx], bases[idx] = self._calcular(f"{m}#{int(k)}", X.iloc[idx])
        return valores, bases

    def valores_base(self, m):
        """Explanation da base inteira (por validação cruzada); calculada uma vez e guardada em data/shap_cache."""
        m = self._registro.raiz(m)
        versao = self._registro.versao

        def calcular():
            X = self._registro.base().X[self._variaveis(m)]
            arq = self._dir_cache / f"classif_{m}_{self.VERSAO_CACHE}_{versao}.npz"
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
                    self._limpa_disco(m)
                except OSError as exc:
                    print("Aviso: não foi possível gravar o cache SHAP:", exc)
            return self._explicacao(m, valores, base, X.values)
        return self._cache.obter(("base", versao, m), calcular)

    def _limpa_disco(self, m, guardar=6):
        """Mantém só os arquivos SHAP mais recentes de cada modelo (o padrão e as últimas calibragens)."""
        arquivos = sorted(self._dir_cache.glob(f"classif_{m}_*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        for velho in arquivos[guardar:]:
            velho.unlink(missing_ok=True)

    def local(self, m, cenario):
        """(valores, base) SHAP de um cenário. `cenario` é uma tupla ordenada de (variável, valor)."""
        m = self._registro.valida(m)
        return self._locais.obter((self._registro.versao, m, cenario), lambda: self._calcular(m, pd.DataFrame([dict(cenario)])))

    # ---------------------------------------------------------------- resumos em texto
    def fatores(self, m, cenario):
        """Três maiores efeitos positivos e negativos: listas de (nome, valor formatado, efeito)."""
        v = dict(cenario)
        efeitos = self.local(m, cenario)[0][0]
        fs = self._variaveis(m)
        ordem = np.argsort(np.abs(efeitos))[::-1]
        item = lambda j: (V.NOME[fs[j]], fmt.val(fs[j], v[fs[j]]), float(efeitos[j]))
        positivos = [item(j) for j in ordem if efeitos[j] > 0][:3]
        negativos = [item(j) for j in ordem if efeitos[j] < 0][:3]
        return positivos, negativos

    def interpretacao(self, m, cenario):
        positivos, negativos = self.fatores(m, cenario)

        def lista(fatores):
            itens = [f"{nome} ({valor})" for nome, valor, _ in fatores]
            return "".join(itens) if len(itens) < 2 else f"{', '.join(itens[:-1])} e {itens[-1]}"

        texto = ""
        if positivos:
            texto += f"Os fatores que mais aumentaram o risco foram {lista(positivos)}. "
        if negativos:
            texto += f"Os fatores que mais reduziram o risco foram {lista(negativos)}."
        return texto.strip()

    def peso_medio(self, m):
        """Média do |SHAP| de cada variável na base."""
        e = self.valores_base(m)
        return dict(zip(self._variaveis(m), np.abs(e.values).mean(axis=0)))

    def fator_principal(self, m):
        """Para cada paciente, a variável de maior |SHAP|."""
        m = self._registro.raiz(m)

        def calcular():
            e = self.valores_base(m)
            fs = self._variaveis(m)
            idx = np.argmax(np.abs(e.values), axis=1)
            return {pid: fs[int(j)] for pid, j in zip(self._registro.base().pids, idx)}
        return self._cache.obter(("principal", self._registro.versao, m), calcular)

    # ---------------------------------------------------------------- gráficos
    def summary(self, m):
        """Summary plot da biblioteca SHAP (shap.plots.beeswarm) com a base inteira: explicação global do modelo.
        Cada ponto é um paciente; as variáveis vêm ordenadas pela média do |SHAP|."""
        m = self._registro.raiz(m)

        def desenhar():
            e = self.valores_base(m)
            with self._render.trava:
                shap.plots.beeswarm(e, max_display=len(e.feature_names), show=False, plot_size=(7.2, 5.2))
                plt.xlabel("Valor SHAP (efeito na probabilidade de doença)")
                return self._render.png()
        return self._imagens.obter(("summary", self._registro.versao, m), desenhar)

    # Explicações locais (deste paciente), com os gráficos nativos da biblioteca SHAP.
    GRAFICOS_LOCAIS = ("force", "bar", "waterfall")

    def explicacao_paciente(self, m, cenario):
        """Explanation do SHAP só com este paciente; os valores das variáveis vão formatados ("2,3 mm", "Masculino")
        em display_data, que é o que os gráficos da biblioteca escrevem ao lado do nome da variável."""
        v = dict(cenario)
        valores, base = self.local(m, cenario)
        fs = self._variaveis(m)
        # A biblioteca apaga zeros no fim do texto (format_value: "0" vira "" e "2,0" vira "2,"); um espaço finíssimo no fim evita isso.
        mostra = [s + "\u200a" if s.endswith("0") else s for s in (fmt.val(f, v[f]) for f in fs)]
        return shap.Explanation(values=np.asarray(valores[0], dtype=float), base_values=float(base),
                                data=np.array([v[f] for f in fs], dtype=float),
                                display_data=np.array(mostra, dtype=object), feature_names=self._nomes(m))

    def grafico_local(self, m, cenario, vis):
        """PNG do force, bar ou waterfall plot do paciente (shap.plots.*), guardado em cache por modelo e cenário."""
        m = self._registro.valida(m)
        vis = vis if vis in self.GRAFICOS_LOCAIS else "force"

        def desenhar():
            e = self.explicacao_paciente(m, cenario)
            with self._render.trava:
                if vis == "force":
                    shap.plots.force(e.base_values, e.values, e.display_data, feature_names=e.feature_names,
                                     matplotlib=True, show=False, figsize=(16, 3.6), text_rotation=20, contribution_threshold=0.05)
                elif vis == "bar":
                    shap.plots.bar(e, max_display=10, show=False)
                else:
                    shap.plots.waterfall(e, max_display=10, show=False)
                return self._render.png()
        return self._imagens.obter((vis, self._registro.versao, m, cenario), desenhar)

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
            fs = self._variaveis(m)
            t = arv.tree_
            v = dict(cenario)
            x = np.array([[v[f] for f in fs]], dtype=np.float32)
            caminho = set(arv.decision_path(x).indices.tolist())
            folha = int(arv.apply(x)[0])
            prop = t.value[:, 0, :] / t.value[:, 0, :].sum(axis=1, keepdims=True)  # proporção sem/com doença por nó

            # Rótulos curtos: nós internos mostram a pergunta; folhas, o resultado.
            rotulos, passos = {}, []
            for no in range(t.node_count):
                if t.children_left[no] == -1:
                    rotulos[no] = f"{100 * prop[no, 1]:.0f}% com\ndoença"
                else:
                    f = fs[t.feature[no]]
                    texto = self._condicao(f, t.threshold[no], True).replace(": ", ":\n", 1).replace(" ≤ ", "\n≤ ", 1)
                    rotulos[no] = "\n".join(textwrap.fill(linha, 20) for linha in texto.split("\n"))
                    if no in caminho:
                        vai_esq = t.children_left[no] in caminho
                        passos.append(f"{self._condicao(f, t.threshold[no], vai_esq)} (paciente: {fmt.val(f, v[f])})")

            with self._render.trava:
                largura = max(16, 0.95 * arv.get_n_leaves())
                fig, ax = plt.subplots(figsize=(largura, 7.5))
                anotacoes = plot_tree(arv, feature_names=self._nomes(m), class_names=["Sem doença", "Com doença"], filled=True, rounded=True,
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
        return self._imagens.obter(("arvore", self._registro.versao, m, cenario), desenhar)
