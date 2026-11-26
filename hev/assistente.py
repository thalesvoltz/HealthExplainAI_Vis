"""Agente conversacional.

Claude: responde SÓ com os dados desta ferramenta. Ele não recebe os dados no texto: consulta
ferramentas (funções Python abaixo) que leem o modelo e as bases, uma espécie de RAG por ferramentas.
Precisa da variável de ambiente ANTHROPIC_API_KEY (uso pago por token na API da Anthropic).

OpenEvidence: a API tem acesso restrito, liberado sob pedido (https://www.openevidence.com/product/api).
Enquanto a chave não existe, a interface monta a pergunta clínica e o usuário a leva para o site.
"""
import json
import os

from . import dados as d

MODELO = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

INSTR = """Você é o assistente do HealthExplainAI Vis, ferramenta de IA explicável (XAI) para profissionais de saúde.
Regras:
1. Responda SOMENTE com informações devolvidas pelas ferramentas, que leem o modelo e os dados desta ferramenta. Não use conhecimento médico externo, diretrizes ou literatura.
2. Se a resposta não estiver nos dados, diga isso em uma frase e sugira a aba "OpenEvidence · literatura médica".
3. Quando a pergunta falar de "este paciente", "esta imagem" ou do que está na tela, comece chamando contexto_da_tela.
4. Português do Brasil, linguagem simples, até 6 frases ou uma lista curta. Não use travessão.
5. Explique o que o modelo faz; não indique conduta clínica.
6. Termine com uma linha "Fontes:" com os códigos de referência devolvidos pelas ferramentas (ex.: D2, M1, X1)."""

r1 = lambda x, n=1: round(float(x), n)
COD = {d.NOME[f].lower(): f for f in d.FEATS}


def _faixa_t(p):
    return d.faixa(p)["t"]


def ferramentas(ctx):
    """Lista de ferramentas; ctx é o estado da tela (módulo, perfil, paciente, cenário, radiografia)."""

    def contexto_da_tela():
        o = {"modulo": {"tb": "exames de imagem (tuberculose)", "meta": "metadados"}.get(ctx.get("view"), "dados clínicos (cardiologia)"),
             "perfil": "gestão" if ctx.get("perfil") == "gestao" else "assistencial"}
        if ctx.get("view") == "tb":
            o["radiografia"] = ctx.get("iid")
        else:
            from . import modelos as M
            t = ctx.get("tarefa") or "classif"
            m = ctx.get("modelo") if ctx.get("modelo") in M.MODELOS[t] else M.PADRAO[t]
            p = d.paciente(ctx.get("pid", "P001"))
            v = ctx.get("wi") or d.real(p)
            res = M.prever(t, m, v)
            o.update(tarefa=M.TAREFAS[t], modelo=M.nome(t, m), paciente=p["pid"],
                     mudancas_simuladas=[f"{d.NOME[f]}: {d.val(f, p[f])} para {d.val(f, v[f])}" for f in d.FEATS if float(v[f]) != float(p[f])])
            if t == "classif":
                o["risco_na_tela_pct"] = r1(res)
                mt = M.metricas_classif(m)
                o["desempenho_modelo"] = {"auc": r1(mt["auc"], 3), "acuracia": r1(mt["acc"], 3), "avaliacao": mt["aval"]}
            elif t == "reg":
                mt = M.metricas_reg(m)
                o.update(fc_max_prevista_bpm=r1(res), fc_max_medida_bpm=float(p["thalach"]), desempenho_modelo={"mae_bpm": r1(mt["mae"]), "r2": r1(mt["r2"], 3)})
            else:
                g, pr = res
                pf = M.perfil_grupos(m)[g]
                o.update(grupo=f"Grupo {g + 1}", certeza_pct=r1(100 * pr[g]), pacientes_no_grupo=pf["n"], com_doenca_no_grupo_pct=r1(100 * pf["doenca"]))
        return o

    def paciente(pid):
        p = d.paciente(pid)
        if not p:
            raise ValueError("Paciente não encontrado. Use P001 a P303.")
        ex, sem = d.explicacoes(p["pid"]), d.similares(d.real(p), p["pid"], 10)
        return {"pid": p["pid"], "variaveis": {d.NOME[f]: d.val(f, p[f]) for f in d.FEATS},
                "risco_modelo_pct": r1(p["p_modelo"] * 100), "faixa": _faixa_t(p["p_modelo"] * 100), "valor_base_modelo_pct": r1(d.valor_base()),
                "desfecho_angiografia": "com doença (estenose > 50%)" if int(p["target"]) else "sem doença",
                "shap": [{"variavel": d.NOME[r["feature"]], "valor": d.val(r["feature"], p[r["feature"]]), "contribuicao_logodds": r1(r["shap"], 3)}
                         for r in sorted(ex, key=lambda r: -abs(r["shap"]))],
                "lime_regras": [{"regra": d.regra_lime(r), "efeito_pp": r1(r["lime"] * 100)} for r in sorted(ex, key=lambda r: -abs(r["lime"]))[:6] if abs(r["lime"]) > 1e-4],
                "semelhantes": {"com_doenca": sum(int(s["target"]) for s in sem), "de": 10, "ids": [s["pid"] for s in sem]},
                "fontes": ["D2", "M1", "X1", "X2"]}

    def simular(pid, mudancas):
        p = d.paciente(pid)
        if not p:
            raise ValueError("Paciente não encontrado.")
        v, feitas = d.real(p), []
        for k, x in (mudancas or {}).items():
            f = k if k in d.FEATS else COD.get(str(k).lower())
            if not f:
                raise ValueError(f"Variável desconhecida: {k}")
            feitas.append(f"{d.NOME[f]}: {d.val(f, v[f])} para {d.val(f, x)}")
            v[f] = float(x)
        return {"pid": p["pid"], "risco_original_pct": r1(d.risco(d.real(p))), "risco_simulado_pct": r1(d.risco(v)), "mudancas": feitas, "fontes": ["M1"]}

    def coorte():
        P = d.pacientes()
        ag = {}
        for r in d.tabela("heart_explanations"):
            ag[r["feature"]] = ag.get(r["feature"], 0) + abs(r["shap"])
        fx = {}
        for r in P:
            t = _faixa_t(r["p_modelo"] * 100)
            fx.setdefault(t, {"pacientes": 0, "com_doenca": 0})
            fx[t]["pacientes"] += 1
            fx[t]["com_doenca"] += int(r["target"])
        med = lambda g, f: r1(sum(float(r[f]) for r in P if int(r["target"]) == g) / max(1, sum(1 for r in P if int(r["target"]) == g)))
        nums = ["age", "trestbps", "chol", "thalach", "oldpeak"]
        return {"n": len(P), "prevalencia_pct": r1(100 * sum(int(r["target"]) for r in P) / len(P)), "faixas": fx,
                "medias_sem_doenca": {d.NOME[f]: med(0, f) for f in nums}, "medias_com_doenca": {d.NOME[f]: med(1, f) for f in nums},
                "peso_medio_shap": sorted([[d.NOME[f], r1(s / len(P), 3)] for f, s in ag.items()], key=lambda x: -x[1]), "fontes": ["D2", "M1", "X1"]}

    def desempenho(dominio):
        tb = dominio == "tuberculose"
        o = {"metricas": [{"modelo": r["model"], "metrica": r["metric"], "valor": r1(r["value"], 3)} for r in d.tabela("tb_metrics" if tb else "heart_metrics")],
             "fontes": ["M2", "D3", "D4", "D5"] if tb else ["M1", "D2"]}
        if tb:
            o["nota"] = "O autor informa o desempenho do ensemble de 3 redes; aqui roda uma rede, em 30 imagens por fonte. Rahman é da mesma origem do treino; Montgomery é externa."
        else:
            o["matriz_confusao"] = [{"real": r["real"], "previsto": r["previsto"], "n": r["n"]} for r in d.tabela("heart_confusion")]
            o["calibracao"] = [{"previsto_pct": r1(c["p"] * 100), "observado_pct": r1(c["o"] * 100), "n": c["n"]} for c in d.calibracao()]
        return o

    def radiografia(iid):
        r = next((x for x in d.imagens() if x["iid"].upper() == str(iid).upper()), None)
        if not r:
            raise ValueError("Radiografia não encontrada.")
        return {"iid": r["iid"], "fonte": r["fonte"], "rotulo": r["label"], "prob_tb_pct": r1(r["p_tb"] * 100),
                "previsao": "tuberculose" if r["p_tb"] >= 0.5 else "sem achados", "foco_gradcam": r["foco"],
                "sexo": r.get("sex") or None, "idade": r.get("age") or None, "laudo": r.get("laudo") or None,
                "fontes": ["M2", "X3", "D4" if r["fonte"].startswith("Montgomery") else "D3"]}

    def radiografias_resumo():
        g = {}
        for r in d.imagens():
            g.setdefault(f"{d.fonte_curta(r)} · {r['label']}", []).append(r)
        return {"grupos": [{"grupo": k, "n": len(rs), "prob_media_pct": r1(100 * sum(r["p_tb"] for r in rs) / len(rs)),
                            "acertos": sum(1 for r in rs if (r["p_tb"] >= 0.5) == (int(r["target"]) == 1))} for k, rs in g.items()],
                "fontes": ["M2", "D3", "D4", "D5"]}

    def metadados():
        return {"dicionario": [{"coluna": f, "nome": d.NOME[f], "descricao": d.DESC[f]} for f in d.FEATS],
                "referencias": [{k: r.get(k) for k in ("ref", "tipo", "titulo", "autoria", "url", "uso")} for r in d.tabela("references")]}

    vazio = {"type": "object", "properties": {}}
    return [
        ("contexto_da_tela", "O que o usuário está vendo: módulo, perfil, paciente ou radiografia, cenário simulado e risco na tela.", vazio, contexto_da_tela),
        ("paciente", "Dados de um paciente de cardiologia (P001 a P303): variáveis, risco, desfecho, SHAP, regras LIME e os 10 pacientes mais parecidos.",
         {"type": "object", "properties": {"pid": {"type": "string"}}, "required": ["pid"]}, paciente),
        ("simular", "Recalcula o risco de um paciente mudando variáveis (e se). Chaves: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, nos códigos da UCI.",
         {"type": "object", "properties": {"pid": {"type": "string"}, "mudancas": {"type": "object", "additionalProperties": {"type": "number"}}}, "required": ["pid", "mudancas"]}, simular),
        ("coorte", "Resumo da base de cardiologia: tamanho, prevalência, faixas de risco, médias por desfecho e peso médio das variáveis.", vazio, coorte),
        ("desempenho", "Métricas dos modelos (card do autor e medido aqui). dominio = cardiologia ou tuberculose.",
         {"type": "object", "properties": {"dominio": {"type": "string", "enum": ["cardiologia", "tuberculose"]}}, "required": ["dominio"]}, desempenho),
        ("radiografia", "Dados de uma radiografia (ex.: RT0015, MC0162_1): fonte, rótulo, probabilidade, foco do Grad-CAM, sexo, idade e laudo.",
         {"type": "object", "properties": {"iid": {"type": "string"}}, "required": ["iid"]}, radiografia),
        ("radiografias_resumo", "Resumo das 60 radiografias por fonte e rótulo: quantidade, probabilidade média e acertos.", vazio, radiografias_resumo),
        ("metadados", "Origem dos datasets e modelos, dicionário de variáveis e referências com links.", vazio, metadados),
    ]


def disponivel():
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def perguntar(historico, pergunta, ctx, max_voltas=6):
    """Roda a conversa com uso de ferramentas e devolve o texto final."""
    import anthropic

    tools = ferramentas(ctx)
    fn = {n: f for n, _, _, f in tools}
    spec = [{"name": n, "description": desc, "input_schema": sch} for n, desc, sch, _ in tools]
    msgs = [{"role": m["role"], "content": m["content"]} for m in historico] + [{"role": "user", "content": pergunta}]
    cli = anthropic.Anthropic()
    for _ in range(max_voltas):
        r = cli.messages.create(model=MODELO, max_tokens=1200, system=INSTR, tools=spec, messages=msgs)
        if r.stop_reason != "tool_use":
            return "".join(b.text for b in r.content if b.type == "text").strip()
        msgs.append({"role": "assistant", "content": [b.model_dump() for b in r.content]})
        res = []
        for b in r.content:
            if b.type == "tool_use":
                try:
                    out = json.dumps(fn[b.name](**(b.input or {})), ensure_ascii=False)
                    res.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
                except Exception as e:  # erro devolvido ao modelo, não à tela
                    res.append({"type": "tool_result", "tool_use_id": b.id, "content": str(e), "is_error": True})
        msgs.append({"role": "user", "content": res})
    return "Não consegui concluir a resposta. Tente reformular a pergunta."


def pergunta_openevidence(ctx):
    if ctx.get("view") == "tb":
        r = d.imagem(ctx.get("iid"))
        if r.get("laudo"):
            return f'Quais achados na radiografia de tórax são mais sugestivos de tuberculose pulmonar ativa, considerando o laudo: "{r["laudo"]}"?'
        return "Qual a acurácia de algoritmos de IA para triagem de tuberculose em radiografia de tórax quando aplicados a populações diferentes da de treino?"
    if ctx.get("view", "cardio") == "cardio" and ctx.get("perfil") != "gestao":
        p = d.paciente(ctx.get("pid", "P001"))
        v = ctx.get("wi") or d.real(p)
        c = max(d.shap(v), key=lambda x: abs(x["c"]))
        nome = d.NOME[c["f"]]
        return (f"Em paciente {'masculino' if int(v['sex']) else 'feminino'} de {int(v['age'])} anos, qual a evidência sobre "
                f"{nome[0].lower() + nome[1:]} ({d.val(c['f'], c['v'])}) como preditor de doença arterial coronariana obstrutiva?")
    return "Quais variáveis clínicas e do teste de esforço têm maior valor preditivo para doença arterial coronariana obstrutiva na angiografia?"
