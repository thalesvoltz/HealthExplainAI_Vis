"""Gráficos Plotly, todos no tema claro."""
import plotly.graph_objects as go

from hev.dominio.formatacao import FaixaRisco
from hev.dominio.formatacao import Formatador as fmt

FONTE = "Plus Jakarta Sans, Segoe UI, sans-serif"
INK, INK2, INK3, LINE = "#141C26", "#4A5666", "#8692A2", "#E3E8EE"
AZUL, VERM, VERDE, AMBAR = "#3D7BF7", "#E5484D", "#22B266", "#F29A1F"


class FabricaFiguras:
    """Monta as figuras Plotly a partir de dados já calculados."""

    CFG = {"displayModeBar": False, "responsive": True}

    def __init__(self, repositorio):
        self._repo = repositorio

    @staticmethod
    def _base(fig, altura, **kw):
        lay = dict(template="plotly_white", height=altura, margin=dict(l=10, r=28, t=20, b=10),
                   font=dict(family=FONTE, color=INK2, size=14), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(family=FONTE, color=INK)), showlegend=False)
        lay.update(kw)
        fig.update_layout(**lay)
        fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
        fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
        return fig

    def roc(self, grupos):
        """grupos: lista de (nome, linhas com fpr/tpr, auc)."""
        cores = [AZUL, AMBAR, VERDE]
        fig = go.Figure()
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=INK3, dash="dot"))
        for i, (nome, linhas, auc) in enumerate(grupos):
            fig.add_trace(go.Scatter(x=[r["fpr"] for r in linhas], y=[r["tpr"] for r in linhas], mode="lines", line=dict(color=cores[i % 3], width=2.4, shape="hv"),
                                     fill="tozeroy" if len(grupos) == 1 else None, fillcolor="rgba(61,123,247,.08)",
                                     name=f"{nome} · AUC {fmt.nf(auc, 3)}", hovertemplate=f"{nome}<br>Falsos alarmes %{{x:.0%}}<br>Sensibilidade %{{y:.0%}}<extra></extra>"))
        self._base(fig, 330, showlegend=True, legend=dict(orientation="h", y=-0.22, x=0))
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="falsos alarmes", constrain="domain")
        fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="sensibilidade", scaleanchor="x", scaleratio=1)
        return fig

    def faixa_rx(self):
        grupos = ["Rahman · Sem achados", "Rahman · Tuberculose", "Montgomery · Sem achados", "Montgomery · Tuberculose"]
        imagens = self._repo.imagens()
        fig = go.Figure()
        for alvo, cor, nome in [(0, AZUL, "Sem achados na base"), (1, VERM, "Tuberculose na base")]:
            g = [r for r in imagens if int(r["target"]) == alvo]
            fig.add_trace(go.Scatter(x=[r["p_tb"] for r in g], y=[f"{self._repo.fonte_curta(r)} · {r['label']}" for r in g], mode="markers",
                                     marker=dict(size=11, color=cor, opacity=.85, line=dict(color="white", width=1)), name=nome,
                                     customdata=[[r["iid"], r["fonte"]] for r in g],
                                     hovertemplate="<b>%{customdata[0]}</b><br>Probabilidade %{x:.1%}<br>%{customdata[1]}<extra></extra>"))
        fig.add_vline(x=0.5, line=dict(color=INK3, dash="dot"), annotation_text="corte 50%", annotation_position="top")
        self._base(fig, 300, showlegend=True, legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=24, b=10))
        fig.update_xaxes(range=[-0.02, 1.02], tickformat=".0%")
        fig.update_yaxes(categoryorder="array", categoryarray=grupos[::-1], automargin=True)
        return fig

    def calibracao(self, p, y, k=5):
        s = sorted(zip(p, y))
        pts = []
        for i in range(k):
            g = s[i * len(s) // k:(i + 1) * len(s) // k]
            pts.append({"p": sum(a for a, _ in g) / len(g), "o": sum(b for _, b in g) / len(g), "n": len(g)})
        fig = go.Figure()
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=INK3, dash="dot"))
        fig.add_trace(go.Scatter(x=[q["p"] for q in pts], y=[q["o"] for q in pts], mode="lines+markers", line=dict(color=AZUL, width=2.2), marker=dict(size=9),
                                 customdata=[q["n"] for q in pts], hovertemplate="Grupo de %{customdata} pacientes<br>Previsto %{x:.0%} · observado %{y:.0%}<extra></extra>"))
        self._base(fig, 330)
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="risco previsto", constrain="domain")
        fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="proporção com doença", scaleanchor="x", scaleratio=1)
        return fig

    def desfecho_faixa(self, pacientes, risco):
        linhas = []
        for k, t, cor in [("alto", "Alto risco", VERM), ("mod", "Risco moderado", AMBAR), ("baixo", "Baixo risco", VERDE)]:
            g = [r for r in pacientes if FaixaRisco.de(risco[r["pid"]]).k == k]
            n, dn = len(g), sum(int(r["target"]) for r in g)
            linhas.append((f"{t} ({n})", 100 * dn / (n or 1), cor, dn, n))
        fig = go.Figure(go.Bar(y=[r[0] for r in linhas], x=[r[1] for r in linhas], orientation="h", marker=dict(color=[r[2] for r in linhas], cornerradius=4),
                               text=[fmt.pct(r[1]) for r in linhas], textposition="outside", cliponaxis=False,
                               customdata=[[r[3], r[4]] for r in linhas], hovertemplate="%{y}<br>%{customdata[0]} de %{customdata[1]} com doença<extra></extra>"))
        self._base(fig, 170, margin=dict(l=10, r=40, t=16, b=10))
        fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
        fig.update_xaxes(range=[0, 105], ticksuffix="%")
        return fig

    def distribuicao(self, riscos):
        cont = [0] * 10
        for r in riscos:
            cont[min(9, int(r // 10))] += 1
        xs = [f"{i * 10}–{(i + 1) * 10}" for i in range(10)]  # o % vai no título do eixo, para os rótulos caberem
        fig = go.Figure(go.Bar(x=xs, y=cont, marker=dict(color=[FaixaRisco.de(i * 10 + 5).cor for i in range(10)], cornerradius=4),
                               text=cont, textposition="outside", cliponaxis=False, hovertemplate="Risco %{x}%<br>%{y} pacientes<extra></extra>"))
        self._base(fig, 340, margin=dict(l=10, r=10, t=20, b=10))
        fig.update_yaxes(showgrid=False, visible=False)
        fig.update_xaxes(tickangle=0, tickfont=dict(size=12), title_text="Risco previsto (%)")  # rótulos sempre na horizontal
        return fig
