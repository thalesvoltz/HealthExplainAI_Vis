"""Agente conversacional: um modelo de linguagem gratuito responde só com os dados desta ferramenta.

Ele não recebe os dados no texto: consulta ferramentas (métodos abaixo) que leem o modelo e as bases,
uma espécie de RAG por ferramentas. O provedor é escolhido em LLM_PROVEDOR (gemini, groq ou ollama), todos
pela API no padrão OpenAI (chat/completions com tools), sem biblioteca extra.
"""
import json
import os

import requests

from hev.dominio import variaveis as V
from hev.dominio.formatacao import FaixaRisco
from hev.dominio.formatacao import Formatador as fmt

INSTRUCOES = """Você é o assistente do HealthExplainAI Vis, ferramenta de IA explicável (XAI) para profissionais de saúde.
Regras:
1. Responda SOMENTE com informações devolvidas pelas ferramentas, que leem o modelo e os dados desta ferramenta. Não use conhecimento médico externo, diretrizes ou literatura.
2. Se a resposta não estiver nos dados, diga isso em uma frase e sugira consultar a OpenEvidence ou o UpToDate (menu "Evidência médica").
3. Quando a pergunta falar de "este paciente", "esta imagem" ou do que está na tela, comece chamando contexto_da_tela.
4. Português do Brasil, linguagem simples, até 6 frases ou uma lista curta. Não use travessão.
5. Explique o que o modelo faz; não indique conduta clínica.
6. Termine com uma linha "Fontes:" com os códigos de referência devolvidos pelas ferramentas (ex.: D2, M1, X1)."""


def _r1(x, n=1):
    return round(float(x), n)


class FerramentasAgente:
    """Ferramentas que o modelo de linguagem pode chamar. `contexto` é o estado da tela (página, perfil, paciente, cenário, imagem)."""

    COD = {V.NOME[f].lower(): f for f in V.FEATS}
    VAZIO = None  # ferramenta sem parâmetros (o Gemini recusa um objeto com "properties" vazio)
    # Mudanças do "e se": uma propriedade por variável (o Gemini não aceita additionalProperties)
    MUDANCAS = {"type": "object", "properties": {f: {"type": "number", "description": V.NOME[f]} for f in V.FEATS}}

    def __init__(self, repositorio, registro, modelo_onnx, contexto, shap=None):
        self._repo = repositorio
        self._registro = registro
        self._onnx = modelo_onnx
        self._shap = shap
        self._ctx = contexto or {}

    def especificacoes(self):
        """Lista de (nome, descrição, esquema JSON, função)."""
        return [
            ("contexto_da_tela", "O que o usuário está vendo: módulo, perfil, paciente ou imagem, cenário simulado e risco na tela.", self.VAZIO, self.contexto_da_tela),
            ("paciente", "Dados de um paciente de cardiologia (P001 a P303): variáveis, risco, desfecho, SHAP, regras LIME e os 10 pacientes mais parecidos.",
             {"type": "object", "properties": {"pid": {"type": "string"}}, "required": ["pid"]}, self.paciente),
            ("simular", "Recalcula o risco de um paciente mudando variáveis (e se). Chaves: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, nos códigos da UCI.",
             {"type": "object", "properties": {"pid": {"type": "string"}, "mudancas": self.MUDANCAS}, "required": ["pid", "mudancas"]}, self.simular),
            ("coorte", "Resumo da base de cardiologia: tamanho, prevalência, faixas de risco, médias por desfecho e peso médio das variáveis.", self.VAZIO, self.coorte),
            ("desempenho", "Métricas dos modelos. Em cardiologia: Acurácia, Precisão, Recall, F1 Score e AUC-ROC dos três modelos (Regressão Logística, Random Forest e XGBoost) com a configuração atual da Calibragem do Modelo, além do valor informado pelo autor. Em mama: métricas da DenseNet121 pronta nas 156 ultrassonografias de teste e matriz de confusão. dominio = cardiologia ou mama.",
             {"type": "object", "properties": {"dominio": {"type": "string", "enum": ["cardiologia", "mama"]}}, "required": ["dominio"]}, self.desempenho),
            ("imagem", "Dados de uma ultrassonografia de mama de teste do BreastMNIST (ex.: MA001): rótulo da base, probabilidade de maligno, previsão e o que cada explicação mostra (região do Grad-CAM, contribuições SHAP das regiões e regiões principais do LIME).",
             {"type": "object", "properties": {"iid": {"type": "string"}}, "required": ["iid"]}, self.imagem),
            ("imagens_resumo", "Resumo das 156 ultrassonografias de teste por rótulo: quantidade, probabilidade média de maligno e acertos, e as faixas de probabilidade.", self.VAZIO, self.imagens_resumo),
            ("metadados", "Origem dos datasets e modelos, dicionário de variáveis e referências com links.", self.VAZIO, self.metadados),
        ]

    def _modelo_paciente(self, pid):
        """Chave do modelo escolhido na tela para este paciente (o da dobra que não o viu, como nos painéis)."""
        return self._registro.chave_paciente(self._registro.valida(self._ctx.get("modelo")), pid)

    def contexto_da_tela(self):
        view = self._ctx.get("view") or "cardio"
        modulo = "metadados" if view.startswith("meta") else ("exames de imagem (câncer de mama, ultrassonografia)" if view == "tb" else "dados clínicos (cardiologia)")
        o = {"modulo": modulo, "perfil": "gestão" if self._ctx.get("perfil") == "gestao" else "assistencial"}
        if view == "tb":
            o["imagem"] = self._ctx.get("iid")
            return o
        m = self._registro.valida(self._ctx.get("modelo"))
        p = self._repo.paciente_ou_primeiro(self._ctx.get("pid"))
        v = self._ctx.get("wi") or self._repo.valores(p)
        mt = self._registro.metricas(m)
        o.update(tarefa="Classificação", modelo=self._registro.nome(m), paciente=p["pid"],
                 mudancas_simuladas=[f"{V.NOME[f]}: {fmt.val(f, p[f])} para {fmt.val(f, v[f])}" for f in V.FEATS if float(v[f]) != float(p[f])],
                 risco_na_tela_pct=_r1(self._registro.prever(self._registro.chave_paciente(m, p["pid"]), v)),
                 desempenho_modelo={"acuracia": _r1(mt["acc"], 3), "precisao": _r1(mt["prec"], 3), "recall": _r1(mt["sens"], 3),
                                    "f1": _r1(mt["f1"], 3), "auc": _r1(mt["auc"], 3)})
        return o

    def paciente(self, pid):
        p = self._repo.paciente(pid)
        if not p:
            raise ValueError("Paciente não encontrado. Use P001 a P303.")
        ex, sem = self._repo.explicacoes(p["pid"]), self._repo.similares(self._repo.valores(p), p["pid"], 10)
        m = self._modelo_paciente(p["pid"])
        risco = self._registro.prever(m, self._repo.valores(p))
        return {"pid": p["pid"], "variaveis": {V.NOME[f]: fmt.val(f, p[f]) for f in V.FEATS},
                "modelo": self._registro.nome(self._ctx.get("modelo")),
                "risco_modelo_pct": _r1(risco), "faixa": FaixaRisco.de(risco).t,
                "valor_base_modelo_pct": _r1(self._onnx.valor_base()),
                "desfecho_angiografia": "com doença (estenose > 50%)" if int(p["target"]) else "sem doença",
                "shap": self._shap_paciente(m, p, ex),
                "lime_regras": [{"regra": self._repo.regra_lime(r), "efeito_pp": _r1(r["lime"] * 100)}
                                for r in sorted(ex, key=lambda r: -abs(r["lime"]))[:6] if abs(r["lime"]) > 1e-4],
                "semelhantes": {"com_doenca": sum(int(s["target"]) for s in sem), "de": 10, "ids": [s["pid"] for s in sem]},
                "fontes": ["D2", "M1", "X1", "X2"]}

    def _shap_paciente(self, m, p, ex):
        """SHAP do modelo escolhido (em pontos percentuais de risco). Sem o serviço SHAP, usa o pré-calculado da regressão."""
        if self._shap is None:
            return [{"variavel": V.NOME[r["feature"]], "valor": fmt.val(r["feature"], p[r["feature"]]), "contribuicao_logodds": _r1(r["shap"], 3)}
                    for r in sorted(ex, key=lambda r: -abs(r["shap"]))]
        cenario = tuple(sorted(self._repo.valores(p).items()))
        valores = self._shap.local(m, cenario)[0][0]
        fs = self._registro.instancia(m).variaveis
        itens = [{"variavel": V.NOME[f], "valor": fmt.val(f, p[f]), "efeito_no_risco_pp": _r1(100 * c)} for f, c in zip(fs, valores)]
        return sorted(itens, key=lambda x: -abs(x["efeito_no_risco_pp"]))

    def simular(self, pid, mudancas):
        p = self._repo.paciente(pid)
        if not p:
            raise ValueError("Paciente não encontrado.")
        v, feitas = self._repo.valores(p), []
        for k, x in (mudancas or {}).items():
            f = k if k in V.FEATS else self.COD.get(str(k).lower())
            if not f:
                raise ValueError(f"Variável desconhecida: {k}")
            feitas.append(f"{V.NOME[f]}: {fmt.val(f, v[f])} para {fmt.val(f, x)}")
            v[f] = float(x)
        m = self._modelo_paciente(p["pid"])
        return {"pid": p["pid"], "modelo": self._registro.nome(m), "risco_original_pct": _r1(self._registro.prever(m, self._repo.valores(p))),
                "risco_simulado_pct": _r1(self._registro.prever(m, v)),
                "mudancas": feitas, "fontes": ["M1"]}

    def coorte(self):
        P = self._repo.pacientes()
        ag = {}
        for r in self._repo.tabela("heart_explanations"):
            ag[r["feature"]] = ag.get(r["feature"], 0) + abs(r["shap"])
        fx = {}
        for r in P:
            t = FaixaRisco.de(r["p_modelo"] * 100).t
            fx.setdefault(t, {"pacientes": 0, "com_doenca": 0})
            fx[t]["pacientes"] += 1
            fx[t]["com_doenca"] += int(r["target"])

        def media(g, f):
            grupo = [float(r[f]) for r in P if int(r["target"]) == g]
            return _r1(sum(grupo) / max(1, len(grupo)))

        nums = ["age", "trestbps", "chol", "thalach", "oldpeak"]
        return {"n": len(P), "prevalencia_pct": _r1(100 * sum(int(r["target"]) for r in P) / len(P)), "faixas": fx, "limites_das_faixas": FaixaRisco.descricao("cardio"),
                "medias_sem_doenca": {V.NOME[f]: media(0, f) for f in nums}, "medias_com_doenca": {V.NOME[f]: media(1, f) for f in nums},
                "peso_medio_shap": sorted([[V.NOME[f], _r1(s / len(P), 3)] for f, s in ag.items()], key=lambda x: -x[1]),
                "fontes": ["D2", "M1", "X1", "G1", "G2"]}

    def desempenho(self, dominio):
        if dominio != "cardiologia":
            m, info = self._repo.metricas_rx(), self._repo.info_rx()
            return {"modelo": info["modelo"], "pronto_sem_treino_aqui": True, "conjuntos": info["n"], "malignas_no_teste": info["malignas_teste"],
                    "acuracia_balanceada_informada_pelo_autor": info["acuracia_balanceada_autor"],
                    "metricas_no_teste": {"acuracia": _r1(m["acc"], 3), "precisao": _r1(m["prec"], 3), "recall": _r1(m["sens"], 3),
                                          "f1": _r1(m["f1"], 3), "auc": _r1(m["auc"], 3)},
                    "classe_positiva": "maligno", "matriz_confusao_teste": [{"real": r["real"], "previsto": r["previsto"], "n": r["n"]} for r in self._repo.confusao_rx()],
                    "corte": 0.5, "fontes": ["M2", "D3", "D4"]}
        o = {"metricas": [{"modelo": r["model"], "metrica": r["metric"], "valor": _r1(r["value"], 3)} for r in self._repo.tabela("heart_metrics")],
             "fontes": ["M1", "D2"]}
        reg = self._registro
        o["modelos_medidos_aqui"] = {reg.nome(m): {"acuracia": _r1(r["acc"], 3), "precisao": _r1(r["prec"], 3), "recall": _r1(r["sens"], 3),
                                                   "f1": _r1(r["f1"], 3), "auc": _r1(r["auc"], 3)}
                                     for m in reg.NOMES for r in [reg.metricas(m)]}
        o["configuracao_de_treino"] = reg.resumo_config() + (" (personalizada na Calibragem do Modelo)" if reg.personalizado else " (padrão)")
        o["modelo_escolhido_na_tela"] = reg.nome(self._ctx.get("modelo"))
        o["matriz_confusao"] = [{"real": r["real"], "previsto": r["previsto"], "n": r["n"]} for r in self._repo.tabela("heart_confusion")]
        o["calibracao"] = [{"previsto_pct": _r1(c["p"] * 100), "observado_pct": _r1(c["o"] * 100), "n": c["n"]} for c in self._repo.calibracao()]
        return o

    def imagem(self, iid):
        r = self._repo.imagem_por_id(iid)
        if not r:
            raise ValueError("Imagem não encontrada.")
        return {"iid": r["iid"], "exame": "ultrassonografia de mama", "conjunto": "teste do BreastMNIST (não visto no treino)", "rotulo_da_base": r["label"],
                "prob_maligno_pct": _r1(r["p"] * 100), "previsao": "maligno" if r["p"] >= 0.5 else "benigno ou normal",
                "gradcam_regiao_de_maior_atencao": r["foco"],
                "shap": {"metodo": "Partition explainer com desfoque (shap.image_plot)", "soma_das_areas_a_favor_de_maligno_pp": _r1(100 * r["shap_pos"]),
                         "soma_das_areas_a_favor_de_benigno_pp": _r1(100 * r["shap_neg"]), "area_que_mais_empurra_para_maligno": r.get("foco_shap")},
                "lime": {"superpixels": r["n_seg"], "das_5_regioes_de_maior_peso_apoiam_a_decisao": r["n_lime"], "contrariam_a_decisao": r.get("n_lime_contra"), "onde_se_concentram_as_que_apoiam": r.get("foco_lime")},
                "fontes": ["M2", "X1", "X2", "X3", "D3"]}

    def imagens_resumo(self):
        g, fx = {}, {}
        for r in self._repo.imagens():
            g.setdefault(r["label"], []).append(r)
            k = FaixaRisco.de(r["p"] * 100, "mama").t
            fx[k] = fx.get(k, 0) + 1
        return {"grupos": [{"rotulo": k, "n": len(rs), "prob_media_maligno_pct": _r1(100 * sum(r["p"] for r in rs) / len(rs)),
                            "acertos": sum(1 for r in rs if (r["p"] >= 0.5) == (int(r["target"]) == 1))} for k, rs in g.items()],
                "faixas_de_probabilidade": fx, "limites_das_faixas": FaixaRisco.descricao("mama"), "fontes": ["M2", "D3", "G3"]}

    def metadados(self):
        return {"dicionario": [{"coluna": f, "nome": V.NOME[f], "descricao": V.DESC[f]} for f in V.FEATS],
                "referencias": [{k: r.get(k) for k in ("ref", "tipo", "titulo", "autoria", "url", "uso")} for r in self._repo.tabela("references")]}


PROVEDORES = {
    # nome: (endereço da API no padrão OpenAI, variável da chave, modelos em ordem de preferência)
    # No plano gratuito do Gemini, um modelo às vezes fica sobrecarregado (503) ou é retirado (404): tenta o próximo.
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
               "gemini-3.5-flash,gemini-3-flash-preview,gemini-3.5-flash-lite,gemini-flash-lite-latest"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "ollama": ("http://localhost:11434/v1", None, "qwen2.5:7b"),  # local, sem chave
}


class AssistenteIA:
    """Conversa com o modelo de linguagem usando as ferramentas acima, até ele dar a resposta final.

    Variáveis de ambiente: LLM_PROVEDOR (padrão gemini), a chave do provedor (GEMINI_API_KEY ou GROQ_API_KEY)
    e, opcional, LLM_MODELO para trocar o modelo padrão.
    """

    def __init__(self, repositorio, registro, modelo_onnx, shap=None, max_voltas=6, tempo_limite=40):
        self._shap = shap
        self._repo = repositorio
        self._registro = registro
        self._onnx = modelo_onnx
        self._max_voltas = max_voltas
        self._tempo_limite = tempo_limite
        self._ultimo_ok = None  # o último modelo que respondeu: é tentado primeiro na próxima chamada

    @property
    def provedor(self):
        nome = os.environ.get("LLM_PROVEDOR", "gemini").strip().lower()
        return nome if nome in PROVEDORES else "gemini"

    @property
    def modelos(self):
        """Modelos em ordem de tentativa (LLM_MODELO aceita um ou vários, separados por vírgula)."""
        lista = [m.strip() for m in (os.environ.get("LLM_MODELO") or PROVEDORES[self.provedor][2]).split(",") if m.strip()]
        if self._ultimo_ok in lista:
            lista.remove(self._ultimo_ok)
            lista.insert(0, self._ultimo_ok)
        return lista

    def _chave(self):
        var = PROVEDORES[self.provedor][1]
        return os.environ.get(var, "").strip() if var else "ollama"

    def disponivel(self):
        return bool(self._chave())

    def aviso_configuracao(self):
        """Texto para a tela quando falta a chave do provedor escolhido."""
        var = PROVEDORES[self.provedor][1]
        return f"Para o assistente responder, defina a chave gratuita {var} (veja o README) e reinicie o app."

    def _chamar(self, mensagens, ferramentas):
        url, _, _ = PROVEDORES[self.provedor]
        limite = False
        for modelo in self.modelos:
            try:
                r = requests.post(f"{url}/chat/completions", timeout=self._tempo_limite,
                                  headers={"Authorization": f"Bearer {self._chave()}", "Content-Type": "application/json"},
                                  json={"model": modelo, "messages": mensagens, "tools": ferramentas, "temperature": 0.2})
            except requests.RequestException:  # sem resposta a tempo: tenta o próximo modelo
                continue
            if r.status_code == 429:
                limite = True
                continue
            if r.status_code in (404, 500, 502, 503, 504):  # retirado ou sobrecarregado
                continue
            r.raise_for_status()
            self._ultimo_ok = modelo
            return r.json()["choices"][0]["message"]
        if limite:
            raise LimiteGratuito()
        raise IndisponivelAgora()

    def perguntar(self, historico, pergunta, contexto):
        tools = FerramentasAgente(self._repo, self._registro, self._onnx, contexto, self._shap).especificacoes()
        funcoes = {nome: f for nome, _, _, f in tools}
        spec = []
        for nome, desc, esquema, _ in tools:
            funcao = {"name": nome, "description": desc}
            if esquema:
                funcao["parameters"] = esquema
            spec.append({"type": "function", "function": funcao})
        msgs = ([{"role": "system", "content": INSTRUCOES}] + [{"role": m["role"], "content": m["content"]} for m in historico]
                + [{"role": "user", "content": pergunta}])
        for _ in range(self._max_voltas):
            resposta = self._chamar(msgs, spec)
            chamadas = resposta.get("tool_calls") or []
            if not chamadas:
                return (resposta.get("content") or "").strip() or "Não consegui gerar uma resposta. Tente reformular a pergunta."
            msgs.append({"role": "assistant", "content": resposta.get("content") or "", "tool_calls": chamadas})
            for c in chamadas:
                nome = c["function"]["name"]
                try:
                    args = json.loads(c["function"].get("arguments") or "{}") or {}
                    out = json.dumps(funcoes[nome](**args), ensure_ascii=False)
                except Exception as e:  # o erro volta para o modelo, não para a tela
                    out = json.dumps({"erro": str(e)}, ensure_ascii=False)
                msgs.append({"role": "tool", "tool_call_id": c.get("id", nome), "name": nome, "content": out})
        return "Não consegui concluir a resposta. Tente reformular a pergunta."


class LimiteGratuito(Exception):
    """O provedor recusou por excesso de pedidos (plano gratuito): basta esperar um pouco."""


class IndisponivelAgora(Exception):
    """Nenhum dos modelos respondeu (sobrecarga momentânea do provedor)."""
