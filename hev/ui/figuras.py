"""Gráficos Plotly, todos no tema claro."""
import plotly.graph_objects as go

from hev.dominio import variaveis as V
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

    def force(self, base, itens, limiar=0.04):
        """Force plot do SHAP: do valor base até a previsão f(x).

        itens: (nome, valor formatado, contribuição em probabilidade 0–1). Vermelho empurra para cima, azul para baixo;
        as maiores contribuições ficam junto de f(x), como no gráfico original da biblioteca SHAP.
        """
        fx = base + sum(c for _, _, c in itens)
        pos = sorted([i for i in itens if i[2] > 0], key=lambda i: -i[2])
        neg = sorted([i for i in itens if i[2] < 0], key=lambda i: i[2])
        segmentos, inicio = [], fx
        for nome, valor, c in pos:  # para a esquerda de f(x)
            segmentos.append((inicio - c, c, nome, valor, VERM))
            inicio -= c
        inicio = fx
        for nome, valor, c in neg:  # para a direita de f(x)
            segmentos.append((inicio, -c, nome, valor, AZUL))
            inicio -= c
        total = sum(abs(c) for _, _, c in itens) or 1
        bordas = [100 * e for e, *_ in segmentos] + [100 * (e + l) for e, l, *_ in segmentos] + [100 * base, 100 * fx]
        folga = (max(bordas) - min(bordas)) * 0.04 + 1
        faixa_x = (max(bordas) - min(bordas)) + 2 * folga
        x_min, x_max = min(bordas) - folga, max(bordas) + folga
        # largura aproximada de um caractere, em unidades do eixo: ~115 caracteres na largura,
        # estimativa folgada para a tela de notebook (em telas maiores sobra espaço, sem sobreposição)
        por_letra = faixa_x / 115
        ocupado = ([], [])         # intervalos já usados por rótulos em cada uma das 2 linhas
        fig = go.Figure()
        for esq, largura, nome, valor, cor in segmentos:
            sinal = "+" if cor == VERM else "−"
            fig.add_trace(go.Bar(y=[0], x=[100 * largura], base=[100 * esq], orientation="h", width=0.5,
                                 marker=dict(color=cor, line=dict(color="white", width=1.5)),
                                 hovertemplate=f"<b>{nome}</b> = {valor}<br>{sinal}{fmt.nf(100 * largura, 1)} p.p.<extra></extra>"))
        # Rótulos: maiores contribuições primeiro; os que não cabem em nenhuma linha ficam só no hover
        for esq, largura, nome, valor, cor in sorted(segmentos, key=lambda s: -s[1]):
            if largura / total < limiar:
                continue
            centro, meia = 100 * (esq + largura / 2), por_letra * max(len(nome), len(valor)) / 2 + por_letra
            centro = min(max(centro, x_min + meia), x_max - meia)  # rótulo inteiro dentro do gráfico, sem cortar na borda
            for linha, usados in enumerate(ocupado):
                if all(centro + meia < a or centro - meia > b for a, b in usados):
                    usados.append((centro - meia, centro + meia))
                    fig.add_annotation(x=centro, y=-0.38 - 0.5 * linha, text=f"{nome}<br><b>{valor}</b>", showarrow=False, yanchor="top",
                                       font=dict(size=13, color=cor))
                    break
        fig.add_vline(x=100 * base, line=dict(color=INK3, dash="dot"))
        fig.add_annotation(x=100 * base, y=0.42, text=f"valor base {fmt.pct(100 * base, 1)}", showarrow=False, yanchor="bottom",
                           font=dict(color=INK2, size=13), bgcolor="white")
        fig.add_vline(x=100 * fx, line=dict(color=INK, width=2))
        fig.add_annotation(x=100 * fx, y=0.62, text=f"<b>f(x) = {fmt.pct(100 * fx, 1)}</b>", showarrow=False, yanchor="bottom",
                           font=dict(color=INK, size=15), bgcolor="white")
        self._base(fig, 290, barmode="overlay", margin=dict(l=10, r=10, t=10, b=10))
        fig.update_yaxes(visible=False, range=[-1.45, 0.95])
        fig.update_xaxes(range=[x_min, x_max], ticksuffix="%", showgrid=False,
                         title_text="← reduz o risco (azul)        probabilidade de doença        aumenta o risco (vermelho) →")
        return fig
