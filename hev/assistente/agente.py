"""Agente conversacional: Claude responde só com os dados desta ferramenta.

Ele não recebe os dados no texto: consulta ferramentas (métodos abaixo) que leem o modelo e as bases,
uma espécie de RAG por ferramentas. Precisa da variável de ambiente ANTHROPIC_API_KEY.
"""
import json
import os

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
    """Ferramentas que o Claude pode chamar. `contexto` é o estado da tela (página, perfil, paciente, cenário, radiografia)."""

    COD = {V.NOME[f].lower(): f for f in V.FEATS}
    VAZIO = {"type": "object", "properties": {}}

    def __init__(self, repositorio, registro, modelo_onnx, contexto):
        self._repo = repositorio
        self._registro = registro
        self._onnx = modelo_onnx
        self._ctx = contexto or {}

    def especificacoes(self):
        """Lista de (nome, descrição, esquema JSON, função)."""
        return [
            ("contexto_da_tela", "O que o usuário está vendo: módulo, perfil, paciente ou radiografia, cenário simulado e risco na tela.", self.VAZIO, self.contexto_da_tela),
            ("paciente", "Dados de um paciente de cardiologia (P001 a P303): variáveis, risco, desfecho, SHAP, regras LIME e os 10 pacientes mais parecidos.",
             {"type": "object", "properties": {"pid": {"type": "string"}}, "required": ["pid"]}, self.paciente),
            ("simular", "Recalcula o risco de um paciente mudando variáveis (e se). Chaves: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, nos códigos da UCI.",
             {"type": "object", "properties": {"pid": {"type": "string"}, "mudancas": {"type": "object", "additionalProperties": {"type": "number"}}}, "required": ["pid", "mudancas"]}, self.simular),
            ("coorte", "Resumo da base de cardiologia: tamanho, prevalência, faixas de risco, médias por desfecho e peso médio das variáveis.", self.VAZIO, self.coorte),
            ("desempenho", "Métricas dos modelos (card do autor e medido aqui). dominio = cardiologia ou tuberculose.",
             {"type": "object", "properties": {"dominio": {"type": "string", "enum": ["cardiologia", "tuberculose"]}}, "required": ["dominio"]}, self.desempenho),
            ("radiografia", "Dados de uma radiografia (ex.: RT0015, MC0162_1): fonte, rótulo, probabilidade, foco do Grad-CAM, sexo, idade e laudo.",
             {"type": "object", "properties": {"iid": {"type": "string"}}, "required": ["iid"]}, self.radiografia),
            ("radiografias_resumo", "Resumo das 60 radiografias por fonte e rótulo: quantidade, probabilidade média e acertos.", self.VAZIO, self.radiografias_resumo),
            ("metadados", "Origem dos datasets e modelos, dicionário de variáveis e referências com links.", self.VAZIO, self.metadados),
        ]

    def contexto_da_tela(self):
        view = self._ctx.get("view") or "cardio"
        modulo = "metadados" if view.startswith("meta") else ("exames de imagem (tuberculose)" if view == "tb" else "dados clínicos (cardiologia)")
        o = {"modulo": modulo, "perfil": "gestão" if self._ctx.get("perfil") == "gestao" else "assistencial"}
        if view == "tb":
            o["radiografia"] = self._ctx.get("iid")
            return o
        m = self._registro.valida(self._ctx.get("modelo"))
        p = self._repo.paciente_ou_primeiro(self._ctx.get("pid"))
        v = self._ctx.get("wi") or self._repo.valores(p)
        mt = self._registro.metricas(m)
        o.update(tarefa="Classificação", modelo=self._registro.nome(m), paciente=p["pid"],
                 mudancas_simuladas=[f"{V.NOME[f]}: {fmt.val(f, p[f])} para {fmt.val(f, v[f])}" for f in V.FEATS if float(v[f]) != float(p[f])],
                 risco_na_tela_pct=_r1(self._registro.prever(self._registro.chave_paciente(m, p["pid"]), v)),
                 desempenho_modelo={"auc": _r1(mt["auc"], 3), "acuracia": _r1(mt["acc"], 3), "avaliacao": mt["aval"]})
        return o

    def paciente(self, pid):
        p = self._repo.paciente(pid)
        if not p:
            raise ValueError("Paciente não encontrado. Use P001 a P303.")
        ex, sem = self._repo.explicacoes(p["pid"]), self._repo.similares(self._repo.valores(p), p["pid"], 10)
        return {"pid": p["pid"], "variaveis": {V.NOME[f]: fmt.val(f, p[f]) for f in V.FEATS},
                "risco_modelo_pct": _r1(p["p_modelo"] * 100), "faixa": FaixaRisco.de(p["p_modelo"] * 100).t,
                "valor_base_modelo_pct": _r1(self._onnx.valor_base()),
                "desfecho_angiografia": "com doença (estenose > 50%)" if int(p["target"]) else "sem doença",
                "shap": [{"variavel": V.NOME[r["feature"]], "valor": fmt.val(r["feature"], p[r["feature"]]), "contribuicao_logodds": _r1(r["shap"], 3)}
                         for r in sorted(ex, key=lambda r: -abs(r["shap"]))],
                "lime_regras": [{"regra": self._repo.regra_lime(r), "efeito_pp": _r1(r["lime"] * 100)}
                                for r in sorted(ex, key=lambda r: -abs(r["lime"]))[:6] if abs(r["lime"]) > 1e-4],
                "semelhantes": {"com_doenca": sum(int(s["target"]) for s in sem), "de": 10, "ids": [s["pid"] for s in sem]},
                "fontes": ["D2", "M1", "X1", "X2"]}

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
        return {"pid": p["pid"], "risco_original_pct": _r1(self._onnx.risco(self._repo.valores(p))), "risco_simulado_pct": _r1(self._onnx.risco(v)),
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
        return {"n": len(P), "prevalencia_pct": _r1(100 * sum(int(r["target"]) for r in P) / len(P)), "faixas": fx,
                "medias_sem_doenca": {V.NOME[f]: media(0, f) for f in nums}, "medias_com_doenca": {V.NOME[f]: media(1, f) for f in nums},
                "peso_medio_shap": sorted([[V.NOME[f], _r1(s / len(P), 3)] for f, s in ag.items()], key=lambda x: -x[1]),
                "fontes": ["D2", "M1", "X1"]}

    def desempenho(self, dominio):
        tb = dominio == "tuberculose"
        o = {"metricas": [{"modelo": r["model"], "metrica": r["metric"], "valor": _r1(r["value"], 3)} for r in self._repo.tabela("tb_metrics" if tb else "heart_metrics")],
             "fontes": ["M2", "D3", "D4", "D5"] if tb else ["M1", "D2"]}
        if tb:
            o["nota"] = "O autor informa o desempenho do ensemble de 3 redes. Aqui roda uma rede, em 30 imagens por fonte. Rahman é da mesma origem do treino e Montgomery é externa."
        else:
            o["matriz_confusao"] = [{"real": r["real"], "previsto": r["previsto"], "n": r["n"]} for r in self._repo.tabela("heart_confusion")]
            o["calibracao"] = [{"previsto_pct": _r1(c["p"] * 100), "observado_pct": _r1(c["o"] * 100), "n": c["n"]} for c in self._repo.calibracao()]
        return o

    def radiografia(self, iid):
        r = self._repo.imagem_por_id(iid)
        if not r:
            raise ValueError("Radiografia não encontrada.")
        return {"iid": r["iid"], "fonte": r["fonte"], "rotulo": r["label"], "prob_tb_pct": _r1(r["p_tb"] * 100),
                "previsao": "tuberculose" if r["p_tb"] >= 0.5 else "sem achados", "foco_gradcam": r["foco"],
                "sexo": r.get("sex") or None, "idade": r.get("age") or None, "laudo": r.get("laudo") or None,
                "fontes": ["M2", "X3", "D4" if r["fonte"].startswith("Montgomery") else "D3"]}

    def radiografias_resumo(self):
        g = {}
        for r in self._repo.imagens():
            g.setdefault(f"{self._repo.fonte_curta(r)} · {r['label']}", []).append(r)
        return {"grupos": [{"grupo": k, "n": len(rs), "prob_media_pct": _r1(100 * sum(r["p_tb"] for r in rs) / len(rs)),
                            "acertos": sum(1 for r in rs if (r["p_tb"] >= 0.5) == (int(r["target"]) == 1))} for k, rs in g.items()],
                "fontes": ["M2", "D3", "D4", "D5"]}

    def metadados(self):
        return {"dicionario": [{"coluna": f, "nome": V.NOME[f], "descricao": V.DESC[f]} for f in V.FEATS],
                "referencias": [{k: r.get(k) for k in ("ref", "tipo", "titulo", "autoria", "url", "uso")} for r in self._repo.tabela("references")]}


class AssistenteClaude:
    """Conversa com o Claude usando as ferramentas acima, até ele dar a resposta final."""

    def __init__(self, repositorio, registro, modelo_onnx, modelo=None, max_voltas=6):
        self._repo = repositorio
        self._registro = registro
        self._onnx = modelo_onnx
        self.modelo = modelo or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        self._max_voltas = max_voltas
        self._cliente = None

    @staticmethod
    def disponivel():
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def _cli(self):
        if self._cliente is None:
            import anthropic  # importado só quando o chat é usado, para o app subir mais rápido
            self._cliente = anthropic.Anthropic()
        return self._cliente

    def perguntar(self, historico, pergunta, contexto):
        tools = FerramentasAgente(self._repo, self._registro, self._onnx, contexto).especificacoes()
        funcoes = {nome: f for nome, _, _, f in tools}
        spec = [{"name": nome, "description": desc, "input_schema": esquema} for nome, desc, esquema, _ in tools]
        msgs = [{"role": m["role"], "content": m["content"]} for m in historico] + [{"role": "user", "content": pergunta}]
        for _ in range(self._max_voltas):
            r = self._cli().messages.create(model=self.modelo, max_tokens=1200, system=INSTRUCOES, tools=spec, messages=msgs)
            if r.stop_reason != "tool_use":
                return "".join(b.text for b in r.content if b.type == "text").strip()
            msgs.append({"role": "assistant", "content": [b.model_dump() for b in r.content]})
            resultados = []
            for b in r.content:
                if b.type != "tool_use":
                    continue
                try:
                    out = json.dumps(funcoes[b.name](**(b.input or {})), ensure_ascii=False)
                    resultados.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
                except Exception as e:  # o erro volta para o modelo, não para a tela
                    resultados.append({"type": "tool_result", "tool_use_id": b.id, "content": str(e), "is_error": True})
            msgs.append({"role": "user", "content": resultados})
        return "Não consegui concluir a resposta. Tente reformular a pergunta."
