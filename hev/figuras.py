"""Gráficos Plotly do HealthExplainAI Vis, todos no tema claro."""
import math

import plotly.graph_objects as go

from . import dados as d

FONTE = "Plus Jakarta Sans, Segoe UI, sans-serif"
INK, INK2, INK3, LINE = "#141C26", "#4A5666", "#8692A2", "#E3E8EE"
AZUL, VERM, VERDE, AMBAR = "#3D7BF7", "#E5484D", "#22B266", "#F29A1F"
CFG = {"displayModeBar": False, "responsive": True}


def _base(fig, h, **kw):
    lay = dict(template="plotly_white", height=h, margin=dict(l=10, r=10, t=10, b=10),
               font=dict(family=FONTE, color=INK2, size=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
               hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(family=FONTE, color=INK)), showlegend=False)
    lay.update(kw)
    fig.update_layout(**lay)
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    return fig


def _sig(z):
    return 100 / (1 + math.exp(-z))


def cascata(v):
    """Gráfico em cascata SHAP: da média do modelo (valor base) até a predição, em log-odds."""
    cs = sorted(d.shap(v), key=lambda c: -abs(c["c"]))
    top, resto = cs[:8], cs[8:]
    rows = [(f"<b>{d.NOME[c['f']]}</b><br><span style='font-size:11px'>{d.val(c['f'], c['v'])}</span>", c["c"], d.NOME[c["f"]], d.val(c["f"], c["v"])) for c in top]
    if resto:
        rows.append((f"<b>Outras {len(resto)} variáveis</b>", sum(c["c"] for c in resto), f"Outras {len(resto)} variáveis", ""))
    acc, bases = d.B, []
    for r in rows:
        bases.append(acc)
        acc += r[1]
    ys = [r[0] for r in rows]
    fig = go.Figure(go.Bar(
        y=ys, x=[r[1] for r in rows], base=bases, orientation="h",
        marker=dict(color=[VERM if r[1] >= 0 else AZUL for r in rows], cornerradius=3),
        text=[("+" if r[1] >= 0 else "−") + d.nf(abs(r[1]), 2) for r in rows], textposition="outside", cliponaxis=False,
        customdata=[[r[2], r[3], "Aumenta" if r[1] >= 0 else "Reduz", d.nf(abs(r[1]), 2)] for r in rows],
        hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>%{customdata[2]} o risco em %{customdata[3]} (log-odds)<extra></extra>"))
    lo = math.floor(min([d.B, acc] + bases + [b + r[1] for b, r in zip(bases, rows)]))
    hi = math.ceil(max([d.B, acc] + bases + [b + r[1] for b, r in zip(bases, rows)]))
    ticks = list(range(lo, hi + 1))
    fig.add_vline(x=d.B, line=dict(color=INK3, dash="dot"), annotation_text=f"base {d.pct(_sig(d.B))}", annotation_position="top")
    fig.add_vline(x=acc, line=dict(color=INK, width=1.5), annotation_text=f"<b>predição {d.pct(_sig(acc))}</b>", annotation_position="top")
    _base(fig, 60 + 38 * len(rows), margin=dict(l=10, r=40, t=30, b=10))
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="", automargin=True)
    fig.update_xaxes(range=[lo - 0.3, hi + 0.3], tickvals=ticks, ticktext=[f"{t:+d} ({d.pct(_sig(t))})".replace("+0", "0") for t in ticks])
    return fig


def lime(pid):
    ex = [r for r in d.explicacoes(pid) if abs(r["lime"]) > 1e-4]
    ex = sorted(ex, key=lambda r: -abs(r["lime"]))[:10]
    fig = go.Figure(go.Bar(
        y=[d.regra_lime(r) for r in ex], x=[r["lime"] * 100 for r in ex], orientation="h",
        marker=dict(color=[VERM if r["lime"] >= 0 else AZUL for r in ex], cornerradius=3),
        text=[("+" if r["lime"] >= 0 else "−") + d.nf(abs(r["lime"]) * 100, 1) + " p.p." for r in ex], textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:.1f} p.p. na probabilidade<extra></extra>"))
    _base(fig, 50 + 36 * len(ex), margin=dict(l=10, r=60, t=10, b=30))
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_xaxes(title_text="← reduz o risco      efeito (p.p.)      aumenta o risco →", zeroline=True, zerolinecolor=INK3)
    return fig


def roc(grupos):
    """grupos: lista de (nome, linhas com fpr/tpr, auc)."""
    cores = [AZUL, AMBAR, VERDE]
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=INK3, dash="dot"))
    for i, (nome, rows, auc) in enumerate(grupos):
        fig.add_trace(go.Scatter(x=[r["fpr"] for r in rows], y=[r["tpr"] for r in rows], mode="lines", line=dict(color=cores[i], width=2.4, shape="hv"),
                                 fill="tozeroy" if len(grupos) == 1 else None, fillcolor="rgba(61,123,247,.08)",
                                 name=f"{nome} · AUC {d.nf(auc, 3)}", hovertemplate=f"{nome}<br>Falsos alarmes %{{x:.0%}}<br>Sensibilidade %{{y:.0%}}<extra></extra>"))
    _base(fig, 330, showlegend=True, legend=dict(orientation="h", y=-0.22, x=0), margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="falsos alarmes", constrain="domain")
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="sensibilidade", scaleanchor="x", scaleratio=1)
    return fig


def faixa_rx():
    grp = ["Rahman · Sem achados", "Rahman · Tuberculose", "Montgomery · Sem achados", "Montgomery · Tuberculose"]
    I = d.imagens()
    fig = go.Figure()
    for tgt, cor, nome in [(0, AZUL, "Sem achados na base"), (1, VERM, "Tuberculose na base")]:
        g = [r for r in I if int(r["target"]) == tgt]
        fig.add_trace(go.Scatter(x=[r["p_tb"] for r in g], y=[f"{d.fonte_curta(r)} · {r['label']}" for r in g], mode="markers",
                                 marker=dict(size=11, color=cor, opacity=.85, line=dict(color="white", width=1)), name=nome,
                                 customdata=[[r["iid"], r["fonte"]] for r in g],
                                 hovertemplate="<b>%{customdata[0]}</b><br>Probabilidade %{x:.1%}<br>%{customdata[1]}<extra></extra>"))
    fig.add_vline(x=0.5, line=dict(color=INK3, dash="dot"), annotation_text="corte 50%", annotation_position="top")
    _base(fig, 300, showlegend=True, legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=24, b=10))
    fig.update_xaxes(range=[-0.02, 1.02], tickformat=".0%")
    fig.update_yaxes(categoryorder="array", categoryarray=grp[::-1], automargin=True)
    return fig


def vazio():
    fig = go.Figure()
    return _base(fig, 40)


def curva_idade(idades, ys, idade_atual, atual, tipo):
    fig = go.Figure()
    if tipo == "classif":
        for a, b, cor, t in [(0, 30, "#E6F6EC", "Baixo"), (30, 60, "#FFF2DE", "Moderado"), (60, 100, "#FDEBEB", "Alto")]:
            fig.add_hrect(y0=a, y1=b, fillcolor=cor, line_width=0, layer="below", annotation_text=f"<b>{t}</b>", annotation_position="top left", annotation_font_color=INK2)
        hov, txt, cor = "%{x} anos<br>Risco %{y:.1f}%<extra></extra>", d.pct(atual), d.faixa(atual)["cor"]
    else:
        hov, txt, cor = "%{x} anos<br>FC máx. prevista %{y:.0f} bpm<extra></extra>", f"{d.nf(atual)} bpm", AZUL
    fig.add_trace(go.Scatter(x=idades, y=ys, mode="lines", line=dict(color=INK, width=2.2), hovertemplate=hov))
    fig.add_trace(go.Scatter(x=[idade_atual], y=[atual], mode="markers+text", text=[f"<b>{txt}</b>"], textposition="top center",
                             marker=dict(size=12, color=cor, line=dict(color="white", width=2)), hoverinfo="skip"))
    _base(fig, 260, margin=dict(l=10, r=10, t=10, b=30))
    if tipo == "classif":
        fig.update_yaxes(range=[0, 100], tickvals=[0, 30, 60, 100], ticktext=["0%", "30%", "60%", "100%"], showgrid=False)
    else:
        fig.update_yaxes(title_text="bpm")
    fig.update_xaxes(range=[29, 81], tickvals=[30, 40, 50, 60, 70, 80], ticktext=[f"{a} anos" for a in range(30, 81, 10)], showgrid=False)
    return fig


def calibracao(p, y, k=5):
    s = sorted(zip(p, y))
    pts = []
    for i in range(k):
        g = s[i * len(s) // k:(i + 1) * len(s) // k]
        pts.append({"p": sum(a for a, _ in g) / len(g), "o": sum(b for _, b in g) / len(g), "n": len(g)})
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=INK3, dash="dot"))
    fig.add_trace(go.Scatter(x=[q["p"] for q in pts], y=[q["o"] for q in pts], mode="lines+markers", line=dict(color=AZUL, width=2.2), marker=dict(size=9),
                             customdata=[q["n"] for q in pts], hovertemplate="Grupo de %{customdata} pacientes<br>Previsto %{x:.0%} · observado %{y:.0%}<extra></extra>"))
    _base(fig, 330, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="risco previsto", constrain="domain")
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="proporção com doença", scaleanchor="x", scaleratio=1)
    return fig


def desfecho_faixa(P, risco):
    rows = []
    for k, t, cor in [("alto", "Alto risco", VERM), ("mod", "Risco moderado", AMBAR), ("baixo", "Baixo risco", VERDE)]:
        g = [r for r in P if d.faixa(risco[r["pid"]])["k"] == k]
        n, dn = len(g), sum(int(r["target"]) for r in g)
        rows.append((f"{t} ({n})", 100 * dn / (n or 1), cor, dn, n))
    fig = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h", marker=dict(color=[r[2] for r in rows], cornerradius=4),
                           text=[d.pct(r[1]) for r in rows], textposition="outside", cliponaxis=False,
                           customdata=[[r[3], r[4]] for r in rows], hovertemplate="%{y}<br>%{customdata[0]} de %{customdata[1]} com doença<extra></extra>"))
    _base(fig, 190, margin=dict(l=10, r=40, t=10, b=30))
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_xaxes(range=[0, 105], ticksuffix="%", title_text="pacientes com doença confirmada")
    return fig


def distribuicao(riscos):
    cont = [0] * 10
    for r in riscos:
        cont[min(9, int(r // 10))] += 1
    xs = [f"{i * 10}–{(i + 1) * 10}%" for i in range(10)]
    fig = go.Figure(go.Bar(x=xs, y=cont, marker=dict(color=[d.faixa(i * 10 + 5)["cor"] for i in range(10)], cornerradius=4),
                           text=cont, textposition="outside", cliponaxis=False, hovertemplate="%{x}<br>%{y} pacientes<extra></extra>"))
    _base(fig, 260, margin=dict(l=10, r=10, t=20, b=10))
    fig.update_yaxes(showgrid=False, visible=False)
    return fig


def fatores(peso):
    rs = sorted(((d.NOME[f], float(s)) for f, s in peso.items()), key=lambda x: -x[1])[:8]
    fig = go.Figure(go.Bar(y=[r[0] for r in rs], x=[r[1] for r in rs], orientation="h", marker=dict(color=AZUL, cornerradius=4),
                           text=[d.nf(r[1], 3) for r in rs], textposition="outside", cliponaxis=False, hovertemplate="%{y}<br>|SHAP| médio %{x:.3f}<extra></extra>"))
    _base(fig, 300, margin=dict(l=10, r=50, t=10, b=10))
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    return fig


def previsto_medido(y, p):
    lo, hi = float(min(min(y), min(p))) - 5, float(max(max(y), max(p))) + 5
    fig = go.Figure()
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color=INK3, dash="dot"))
    fig.add_trace(go.Scatter(x=list(y), y=list(p), mode="markers", marker=dict(color=AZUL, size=7, opacity=.7),
                             customdata=M_PIDS(), hovertemplate="%{customdata}<br>Medida %{x:.0f} bpm · prevista %{y:.0f} bpm<extra></extra>"))
    _base(fig, 330, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(range=[lo, hi], title_text="FC máxima medida (bpm)")
    fig.update_yaxes(range=[lo, hi], title_text="FC máxima prevista (bpm)", scaleanchor="x", scaleratio=1)
    return fig


def M_PIDS():
    return [r["pid"] for r in d.pacientes()]


def residuos(err):
    fig = go.Figure(go.Histogram(x=list(err), nbinsx=24, marker=dict(color=AZUL, line=dict(color="white", width=1)),
                                 hovertemplate="Erro %{x} bpm<br>%{y} pacientes<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK3, dash="dot"))
    _base(fig, 330, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(title_text="medido − previsto (bpm)")
    fig.update_yaxes(title_text="pacientes")
    return fig


CORES_G = [VERDE, AMBAR, VERM]


def mapa_grupos(xy, lab):
    fig = go.Figure()
    pids = M_PIDS()
    for g in range(int(max(lab)) + 1):
        idx = [i for i, l in enumerate(lab) if l == g]
        fig.add_trace(go.Scatter(x=[xy[i][0] for i in idx], y=[xy[i][1] for i in idx], mode="markers", name=f"Grupo {g + 1}",
                                 marker=dict(color=CORES_G[g % 3], size=8, opacity=.8, line=dict(color="white", width=1)),
                                 customdata=[pids[i] for i in idx], hovertemplate="%{customdata}<br>Grupo " + str(g + 1) + "<extra></extra>"))
    _base(fig, 330, showlegend=True, legend=dict(orientation="h", y=-0.15), margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(title_text="componente 1", zeroline=False)
    fig.update_yaxes(title_text="componente 2", zeroline=False)
    return fig


def perfil_grupos(pf):
    feats = d.FEATS
    z = [[q["z"][f] for f in feats] for q in pf]
    txt = [[d.val(f, q["medias"][f]) if f not in d.CAT else d.nf(q["medias"][f], 1) for f in feats] for q in pf]
    fig = go.Figure(go.Heatmap(z=z, x=[d.NOME[f] for f in feats], y=[f"Grupo {q['grupo'] + 1}" for q in pf], zmid=0, zmin=-1.5, zmax=1.5,
                               colorscale=[[0, AZUL], [0.5, "#F5F7FA"], [1, VERM]], text=txt,
                               hovertemplate="%{y} · %{x}<br>média %{text}<br>%{z:.2f} desvios da média<extra></extra>", colorbar=dict(title="desvios", thickness=10)))
    _base(fig, 330, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(tickangle=-35, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig
