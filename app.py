"""HealthExplainAI Vis: framework interativo de IA explicável para saúde (Python + Dash).

Rodar:  python app.py   e abrir http://localhost:8050
Módulos: Dados Clínicos (cardiologia), Exames de Imagem (tuberculose), metadados por área,
         Agente conversacional (Claude com dados do modelo + OpenEvidence).
"""
import base64
import io
import os

import threading

import dash_bootstrap_components as dbc
import numpy as np
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from hev import assistente as A
from hev import dados as d
from hev import figuras as F
from hev import modelos as M
from hev import xai


class DashboardApplication:
    """Cria e inicia a aplicação Dash, mantendo acessíveis o app e o servidor WSGI."""

    def __init__(self):
        self.app = Dash(
            __name__,
            title="HealthExplainAI Vis",
            suppress_callback_exceptions=True,
            external_stylesheets=[
                "https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap"
            ],
        )
        self.server = self.app.server

    def run(self):
        """Inicia o servidor usando as opções definidas pelo ambiente."""
        self.app.run(
            debug=os.environ.get("DEBUG") == "1",
            host="0.0.0.0",
            port=int(os.environ.get("PORT", 8050)),
        )


# Instância principal. O alias `app` mantém compatibilidade com os callbacks e o deploy WSGI.
dashboard = DashboardApplication()
app = dashboard.app
server = dashboard.server

# Textos de ajuda usados nos ícones informativos das páginas e dos gráficos.
INFO = {
    "risco": ("Risco previsto", "Este valor representa a probabilidade estimada pelo modelo de haver estreitamento superior a 50% em uma artéria coronária, confirmado pelo critério usado na angiografia do estudo original. Riscos abaixo de 30% são considerados baixos. Entre 30% e 60%, o risco é moderado. A partir de 60%, o risco é alto. O resultado é uma estimativa populacional. Não é um diagnóstico isolado. Considere exames, sinais, contexto clínico e julgamento profissional."),
    "base": ("Valor base do modelo", "É a previsão inicial antes de considerar as características específicas deste paciente. Mostra o comportamento médio da base utilizada. A explicação SHAP soma os efeitos individuais das variáveis a partir desse ponto: contribuições vermelhas aumentam o risco e contribuições azuis diminuem o risco."),
    "shap": ("Valores SHAP", "SHAP responde à pergunta: quanto cada característica mudou a previsão deste paciente em relação à previsão média da base? Barras à direita ou vermelhas empurram o risco para cima. Barras à esquerda ou azuis empurram para baixo. Quanto maior o comprimento da barra, maior o impacto daquela variável na previsão apresentada."),
    "lime": ("Regras LIME", "LIME cria uma explicação local com regras simples para o paciente atual. Por exemplo, uma variável pode indicar que depressão elevada do segmento ST aumenta a previsão. As barras vermelhas mostram fatores que favorecem a doença e as azuis fatores que a reduzem. LIME explica o comportamento aproximado ao redor deste paciente. Não descreve a causa clínica nem o efeito de tratar uma variável."),
    "whatif": ("Simulação de Cenários (What-if)", "Altere o valor das variáveis para testar o impacto de mudanças no diagnóstico previsto. É uma simulação hipotética do modelo, não o efeito de um tratamento."),
    "idade": ("Risco conforme a idade", "Mantém todas as outras variáveis do cenário e varia só a idade de 30 a 80 anos. O ponto marca a idade atual."),
    "roc": ("Curva ROC", "A curva mostra como o modelo equilibra sensibilidade e falsos positivos em diferentes pontos de corte. Sensibilidade é a capacidade de encontrar pacientes com doença. Falso positivo é classificar como doente quem não tem. Quanto mais próxima a curva do canto superior esquerdo, melhor. AUC 0,5 indica desempenho semelhante ao acaso e 1,0 separação perfeita."),
    "calib": ("Calibração", "Os pacientes são divididos em grupos pelo risco previsto e a proporção real de doença é comparada a esse risco. Quando os pontos ficam próximos da linha diagonal, um risco previsto de 40%, por exemplo, corresponde aproximadamente a doença em 40% dos pacientes desse grupo."),
    "matriz": ("Matriz de confusão", "A matriz resume acertos e erros ao usar o corte de 50%. VP são doentes corretamente identificados. FN são doentes não identificados. FP são alarmes em pacientes sem doença. VN são ausências corretamente identificadas."),
    "metricas": ("Métricas", "Valores informados pelo autor do modelo no teste dele e valores medidos aqui. A base inclui pacientes usados no treino do autor, por isso pode parecer melhor do que seria em pacientes novos."),
    "faixas": ("Faixas de risco", "Mesmas faixas do semáforo: verde abaixo de 30%, âmbar de 30% a 60%, vermelho a partir de 60%. Clique num cartão para filtrar a lista."),
    "desfecho": ("Desfecho por faixa", "Para cada faixa de risco do modelo, quantos pacientes tinham de fato doença na angiografia. Se as faixas fazem sentido, a vermelha deve ter muito mais doentes que a verde."),
    "dist": ("Distribuição do risco previsto", "Quantos pacientes caem em cada faixa de 10 pontos percentuais de risco."),
    "fatores": ("Fatores que mais pesam", "Média do peso absoluto (SHAP) de cada variável nas previsões de todos os pacientes."),
    "gradcam": ("Grad-CAM", "Cores quentes marcam as áreas da imagem que mais empurraram a decisão para tuberculose. Não é o contorno da lesão: é onde o modelo prestou atenção."),
    "probs": ("Probabilidades", "Saída do modelo pronto JRLR22/rt26 (DenseNet121) para as duas classes. O corte usado é 50%."),
    "fonte": ("Fonte da imagem", "Rahman é da mesma origem das imagens de treino do modelo. Montgomery vem de outro hospital: mostra se o modelo funciona fora da base em que foi treinado."),
    "reg": ("FC máxima prevista", "Frequência cardíaca máxima no teste de esforço que o modelo de regressão espera para este paciente, a partir das outras 12 variáveis. Comparar com o valor medido ajuda a ver se o paciente atingiu menos que o esperado."),
    "grupo": ("Grupo do paciente", "Grupo de pacientes parecidos encontrado pelo algoritmo de agrupamento, sem usar o diagnóstico. Os grupos são numerados da menor para a maior proporção de doença na base."),
    "summary": ("Resumo geral SHAP", "Este gráfico resume o modelo para todos os pacientes. Cada ponto representa um paciente e cada linha representa uma variável. Pontos à direita mostram que a variável aumentou a previsão. Pontos à esquerda mostram que ela reduziu a previsão. Vermelho indica valor alto da variável e azul indica valor baixo."),
    "force": ("Force plot (SHAP)", "Explica a previsão deste paciente: parte do valor base (média do modelo) e mostra as variáveis que empurram para cima (vermelho) e para baixo (azul) até chegar ao valor previsto, f(x)."),
    "dep": ("Dependence plot (SHAP)", "Mostra como o efeito de uma variável muda conforme o valor dela, para todos os pacientes. A cor indica a variável que mais interage com ela."),
    "prevmed": ("Previsto × medido", "Cada ponto é um paciente. Quanto mais perto da diagonal, mais certa a previsão. Valores previstos com validação cruzada."),
    "metricas_reg": ("Métricas de regressão", "MAE: erro médio em bpm. RMSE: parecido, mas pesa mais os erros grandes. R²: quanto da variação da FC máxima o modelo explica (1 é perfeito, 0 é o mesmo que usar a média)."),
    "pca": ("Mapa dos pacientes", "As 13 variáveis resumidas em 2 dimensões (PCA), só para visualizar. Cada ponto é um paciente, colorido pelo grupo."),
    "perfil": ("Perfil dos grupos", "Para cada grupo, quanto a média de cada variável está acima (vermelho) ou abaixo (azul) da média da base, em desvios-padrão."),
    "strip": ("Probabilidade por fonte e rótulo", "Cada ponto é uma radiografia. Na fonte Rahman o modelo separa bem os grupos. Na Montgomery, quase tudo fica abaixo do corte. Clique num ponto para abrir a imagem."),
}

# Ícones SVG e suas formas, reutilizados no menu lateral.
ICON = {
    "cardio": "M4 19V5M4 19h16M8 15l3-4 3 2 5-6",
    "tb": "M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M9 12a3 3 0 1 0 6 0a3 3 0 1 0-6 0",
    "meta": "M5 6c0-1.7 3.1-3 7-3s7 1.3 7 3-3.1 3-7 3-7-1.3-7-3zM5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3",
    "chat": "M4 5h16v11H9l-5 4zM8 10h8M8 13h5",
    "ext": "M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5",
}


class DashboardComponents:
    """Centraliza a criação dos componentes visuais simples compartilhados pelas páginas."""

    def __init__(self):
        self._info_id = 0

    def info(self, key):
        """Cria o ícone e o popover com a explicação associada."""
        self._info_id += 1
        element_id = f"info-{key}-{self._info_id}"
        title, text = INFO[key]
        return html.Span([
            html.Button("i", id=element_id, className="info", type="button",
                        **{"aria-label": f"Como ler: {title}"}),
            dbc.Popover([dbc.PopoverHeader(title), dbc.PopoverBody(text)],
                        target=element_id, trigger="hover focus", placement="bottom"),
        ])

    @staticmethod
    def chip(probability, text=None, css_class=None):
        """Cria a etiqueta colorida correspondente a uma faixa de risco."""
        risk_band = d.faixa(probability)
        return html.Span([html.I(), text or risk_band["t"]],
                         className=f"chip {css_class or risk_band['cls']}")

    @staticmethod
    def card(*children, cls="", **attributes):
        """Cria o contêiner visual padrão usado nos cartões do dashboard."""
        return html.Section(list(children), className=f"card {cls}", **attributes)

    @staticmethod
    def segmented_control(element_id, options, value):
        """Cria um controle de opções em formato segmentado."""
        return dcc.RadioItems(
            id=element_id,
            options=[{"label": label, "value": option} for option, label in options],
            value=value,
            className="seg",
            inline=True,
        )

    @staticmethod
    def svg(path):
        """Gera um ícone SVG simples para a navegação."""
        source = (
            "data:image/svg+xml;utf8,"
            + f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
            f"stroke='%234A5666' stroke-width='1.8' stroke-linecap='round' "
            f"stroke-linejoin='round'><path d='{path}'/></svg>"
        )
        return html.Img(src=source, className="ico", alt="")


# Instância compartilhada para manter IDs únicos nos popovers de toda a página.
components = DashboardComponents()
info = components.info
chip = components.chip
card = components.card
seg = components.segmented_control
svg = components.svg


# Rotas e títulos apresentados no cabeçalho de cada página.
ROTAS = {
    "/": "cardio",
    "/imagem": "tb",
    "/metadados": "meta_cardio",
    "/metadados/cardio": "meta_cardio",
    "/metadados/imagem": "meta_imagem",
}
TITULOS = {
    "cardio": ("Dados Clínicos", "Risco de Doença Coronariana", "Pacientes"),
    "tb": ("Exames de Imagem", "Grad-CAM em radiografia de tórax", "Radiografias"),
    "meta_cardio": ("Dados Clínicos", "Metadados", None),
    "meta_imagem": ("Exames de Imagem", "Metadados", None),
}

# ---------------------------------------------------------------------------
# Layout geral: estado da sessão, menu lateral, cabeçalho e janela do assistente.
app.layout = html.Div([
    dcc.Location(id="url"),
    dcc.Store(id="st-pid", data="P001", storage_type="session"),
    dcc.Store(id="st-iid", data="RT0015", storage_type="session"),
    dcc.Store(id="st-wi", data=None),
    dcc.Store(id="st-cen", data=None),
    dcc.Store(id="st-tarefa", data="classif", storage_type="session"),
    dcc.Store(id="st-modelo", data={"classif": "lr", "reg": "rf", "nsup": "kmeans"}, storage_type="session"),
    dcc.Store(id="st-hist", data=[], storage_type="session"),
    dcc.Store(id="st-chat", data=[], storage_type="session"),
    dcc.Store(id="st-band", data=None), dcc.Store(id="st-tband", data=None), dcc.Store(id="st-more", data=25),
    dcc.Download(id="dl"),
    html.Div([
        html.Aside([
            html.Div([html.Span(html.Img(src="data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M3 12h4l2-5 4 10 2-5h6'/></svg>", alt=""), className="logo"),
                      html.B("HealthExplainAI Vis")], className="brand"),
            html.Nav([
                html.Div([
                    dcc.Link([svg(ICON["cardio"]), html.Span("Dados Clínicos")], href="/", id="nav-cardio", className="nav-link"),
                    dcc.Link([svg(ICON["meta"]), html.Span("Metadados")], href="/metadados/cardio", id="nav-meta-cardio", className="nav-link nav-sub-link"),
                ], className="nav-group"),
                html.Div([
                    dcc.Link([svg(ICON["tb"]), html.Span("Exames de Imagem")], href="/imagem", id="nav-tb", className="nav-link"),
                    dcc.Link([svg(ICON["meta"]), html.Span("Metadados")], href="/metadados/imagem", id="nav-meta-imagem", className="nav-link nav-sub-link"),
                ], className="nav-group"),
            ], id="nav"),
            html.Div([
                html.P("Evidência médica", className="side-h"),
                html.Button([svg(ICON["ext"]), html.Span("OpenEvidence")], id="ext-oe", className="nav-link", type="button"),
                html.Button([svg(ICON["ext"]), html.Span("UpToDate")], id="ext-utd", className="nav-link", type="button"),
                html.P("Abrem o site numa janela ao lado (sem API).", className="side-note"),
            ], className="side-sec"),
            html.Div([
                html.B([svg(ICON["chat"]), " Dashboard Conversacional"]),
                html.P("Tire aqui suas dúvidas específicas com o agente de IA."),
                html.Button("Perguntar", id="open-chat", className="btn pri", type="button"),
            ], className="side-ai"),
        ], className="side"),
        html.Div([
            html.Header([
                html.Div([html.Small(id="eyebrow"), html.B(id="vtitle")], className="where"),
                html.Div([html.Span("Visão:", className="ctl-label"), seg("perfil", [("assist", "Assistencial"), ("gestao", "Gestão")], "assist")], id="ctrls", className="ctrls"),
            ], className="topbar"),
            html.Main(id="content", className="content"),
        ], className="main"),
    ], className="app"),
    dbc.Modal([
        dbc.ModalHeader(dbc.ModalTitle([html.Span("Assistente IA · Claude"), html.Small(id="chat-ctx", className="tiny d-block")])),
        dbc.ModalBody(html.Div([
            html.P("Assistente com RAG (geração aumentada por recuperação): a cada pergunta, o Claude consulta o modelo e os dados desta ferramenta (pacientes, radiografias, SHAP, LIME, Grad-CAM e métricas) e responde só com o que encontrou. Não usa conhecimento médico externo.", className="note"),
            html.Div(id="chat-off", className="warn-t"),
            dcc.Loading(html.Div(id="chat-log", className="log"), type="dot", color="#2F6BEA"),
            html.Div(id="chips", className="chips"),
            html.Div([dcc.Textarea(id="q", placeholder="Ex.: por que o risco deste paciente está nesse nível?", rows=2),
                      html.Button("Perguntar", id="send", className="btn pri", type="button")], className="ask"),
            html.Button("Nova conversa", id="chat-new", className="lnk", type="button"),
        ], className="dlg-p")),
    ], id="chat-modal", size="lg", centered=True, scrollable=True),
])


# ---------------------------------------------------------------------------
# Montagem das páginas: funções daqui retornam componentes Dash sem registrar callbacks.
def barra_modelo(tarefa, modelo, so_classif=False):
    suf = "-g" if so_classif else ""
    t = "classif"
    return card(html.Div([
        html.Span("Selecione o Modelo de Classificação:", className="ctl-label"),
        dcc.RadioItems(
            id="modelo" + suf,
            options=[{"label": n, "value": k} for k, n in M.MODELOS[t].items()],
            value=modelo if modelo in M.MODELOS[t] else M.PADRAO[t],
            className="model-options",
            inline=False,
        ),
    ], className="hrow modelbar"), cls="card-slim")


def pg_cardio(pid, tarefa, modelo=None):
    p = d.paciente(pid) or d.pacientes()[0]
    nums = [f for f in d.NUMF if not (tarefa == "reg" and f == M.REG_ALVO)]
    wi_num = [html.Div([
        html.Label([d.NOME[f], html.Output(id={"t": "wl", "f": f})], htmlFor=f"wn-{f}"),
        dcc.Slider(id={"t": "wn", "f": f}, min=d.RANGE[f][0], max=d.RANGE[f][1], step=d.RANGE[f][2], value=float(p[f]), marks=None, updatemode="mouseup"),
        html.Small(id={"t": "wp", "f": f}),
    ], className="wi-r") for f in nums]
    wi_cat = [html.Div([html.Label(d.NOME[f]), dcc.Dropdown(id={"t": "wc", "f": f}, options=[{"label": t, "value": k} for k, t in d.CAT[f].items()],
                                                            value=int(p[f]), clearable=False, searchable=False)], className="wi-r") for f in d.CATF]
    alvo_reg = "Com a regressão, a FC máxima no esforço é o que o modelo prevê, por isso ela sai dos controles." if tarefa == "reg" else ""
    return [
        html.Div([
            barra_modelo(tarefa, modelo),
            card(html.Div([
                html.Div([html.Div([html.Span("Paciente", className="eyebrow"), html.Span(id="sim-chip")], className="hrow"),
                          html.Div([dcc.Dropdown(id="pid", options=[{"label": r["pid"], "value": r["pid"]} for r in d.pacientes()], value=p["pid"], clearable=False, style={"width": "130px"})], className="pt-sel"),
                          html.Div(id="pt-desc", className="patient-details")]),
                html.Div(id="risk-box", className="risk"),
            ], className="pt")),
        ], className="top-clinical-grid"),
        card(html.Div([
                       html.H3(["Contribuição das Variáveis para a Previsão ", html.Span(id="xai-info")]),
                       html.Div([
                           html.Div([html.Span("Método", id="xai-label", className="ctl-label"),
                                     dcc.Dropdown(id="xai", options=[{"label": "SHAP", "value": "shap"}, {"label": "LIME", "value": "lime"}],
                                                  value="shap", clearable=False, searchable=False, style={"width": "180px"})], className="xai-control"),
                           html.Div([html.Span("Visualização", className="ctl-label"),
                                     dcc.Dropdown(id="shapv", options=[{"label": "Summary plot", "value": "summary"},
                                                                       {"label": "Force plot", "value": "force"},
                                                                       {"label": "Dependence plot", "value": "dep"}],
                                                  value="summary", clearable=False, searchable=False, style={"width": "210px"})], id="shapv-box", className="xai-control"),
                       ], className="xai-control-row")], className="xai-header"),
             html.Div([html.Label("Variável do Dependence plot", className="sm", htmlFor="dep-f"),
                       dcc.Dropdown(id="dep-f", clearable=False, searchable=False, style={"width": "260px"})], id="dep-box", className="hrow", style={"display": "none"}),
             html.P(id="xai-cap", className="tiny"),
             dcc.Loading(html.Img(id="xai-img", className="xai-img", alt="Gráfico de explicação"), type="dot", color="#2F6BEA"),
             html.Div(id="xai-foot", className="xai-foot"), id="xai-card"),
        card(html.Div([html.H3(["Simulação de Cenários (What-if) ", info("whatif")]), html.Button("Restaurar", id="wi-reset", className="btn ghost", type="button")], className="card-h"),
             html.P(["Altere uma ou mais características para observar como altera a previsão do modelo. ",
                     "Esta é uma simulação de associação, não previsão do efeito de uma intervenção ou tratamento. ", alvo_reg], className="explanation"),
             html.Div(wi_num, className="wi wi-num"), html.Div(wi_cat, className="wi wi-sel"),
             html.Div([html.Button("Salvar cenário", id="save", className="btn", type="button"),
                       html.Button("Exportar CSV", id="export", className="btn ghost", type="button")], className="hrow"),
             html.Div(id="hist-box"), id="whatif"),
        card(html.Div([html.H3([("Previsão conforme a idade " if tarefa == "reg" else "Risco conforme a idade "), info("idade")]), html.Span(id="idade-cap", className="tiny")], className="card-h"),
             dcc.Graph(id="age-graph", config=F.CFG, className="xai-fig"),
             html.P("O gráfico altera somente a idade, de 30 a 80 anos, enquanto mantém todas as demais características do cenário atual. Ele mostra como o modelo reage à idade em isolado. O ponto destacado representa a idade do paciente selecionado. A curva não demonstra causalidade, risco absoluto ao longo da vida ou uma recomendação individual.", className="explanation"),
             style={"display": "none"} if tarefa == "nsup" else {}),
        card(html.Div([
            html.H3("Desempenho do Modelo"),
            html.Div([
                html.Span("Visualização", className="ctl-label"),
                dcc.Dropdown(id="perf-view", options=[
                    {"label": "Curva ROC", "value": "roc"},
                    {"label": "Calibração", "value": "calib"},
                    {"label": "Matriz de confusão", "value": "matriz"},
                ], value="roc", clearable=False, searchable=False, style={"width": "230px"}),
            ], className="xai-control"),
        ], className="performance-header"),
             html.Div(id="perf", className="performance-view"),
             html.Div(id="perf-metrics", className="performance-metrics"),
             cls="performance-card"),
    ]


def matriz(rows, labs):
    N, P = labs
    g = lambda r, p: next((x["n"] for x in rows if x["real"] == r and x["previsto"] == p), 0)
    vp, fn, fp, vn = g(P, P), g(P, N), g(N, P), g(N, N)
    c = lambda n, k, ok: html.Div([str(n), html.Small(k)], className=f"c {'ok' if ok else 'bad'}")
    return html.Div([
        html.Div([html.Span(), html.Span(["Previsto", html.Br(), P.lower()], className="tiny"), html.Span(["Previsto", html.Br(), N.lower()], className="tiny"),
                  html.Span(P, className="tiny"), c(vp, "VP", 1), c(fn, "FN", 0),
                  html.Span(N, className="tiny"), c(fp, "FP", 0), c(vn, "VN", 1)], className="cm"),
        html.P(f"Sensibilidade {d.pct(100 * vp / (vp + fn or 1))} · especificidade {d.pct(100 * vn / (vn + fp or 1))} · n = {vp + fn + fp + vn}", className="sm muted"),
    ])


def metricas(rows):
    mods = list(dict.fromkeys(r["model"] for r in rows))
    mets = list(dict.fromkeys(r["metric"] for r in rows))
    val = lambda m, k: next((d.pct(r["value"] * 100, 1) for r in rows if r["model"] == m and r["metric"] == k), "—")
    return html.Div(html.Table([html.Thead(html.Tr([html.Th("Métrica")] + [html.Th(m) for m in mods])),
                                html.Tbody([html.Tr([html.Td(k)] + [html.Td(val(m, k), className="n") for m in mods]) for k in mets])]), className="tbl-w")


def pg_cardio_g(modelo=None):
    return [
        barra_modelo("classif", modelo, so_classif=True),
        html.Div([html.Div([html.P("Dados Clínicos · doença coronariana", className="eyebrow"), html.H2("Todos os pacientes", className="big-h")]),
                  html.Span(id="g-cap", className="muted sm")], className="sec-h"),
        html.Div(id="bands", className="bands"),
        html.P(["Cada linha mostra o risco previsto pelo modelo de classificação escolhido e a cor da faixa: verde abaixo de 30%, âmbar de 30% a 60%, vermelho a partir de 60%. Clique numa linha para abrir a análise individual. ", info("faixas")], className="hint"),
        card(html.Div([dcc.Input(id="busca", type="text", placeholder="Buscar por ID…", debounce=False, style={"width": "180px"}),
                       html.Label("Sexo", className="sm"),
                       dcc.Dropdown(id="sx", options=[{"label": "Todos", "value": "todos"}, {"label": "Feminino", "value": "0"}, {"label": "Masculino", "value": "1"}],
                                    value="todos", clearable=False, searchable=False, style={"width": "150px"}),
                       html.Span(className="sp"), html.Span(id="n-lista", className="tiny")], className="hrow"),
             html.Div(id="tab-pac", className="tbl-w"),
             html.Div(html.Button(id="more", className="btn", type="button"), id="more-box", className="hrow", style={"justifyContent": "center"})),
        html.Div([html.H2("Visão da população"), html.Span(id="pop-cap", className="muted sm")], className="sec-h"),
        card(html.H3(["Desfecho por faixa de risco ", info("desfecho")]), dcc.Graph(id="g-desf", config=F.CFG),
             html.P("Percentual de pacientes com doença confirmada na angiografia em cada faixa.", className="tiny")),
        html.Div([
            card(html.Div([html.H3(["Distribuição do risco previsto ", info("dist")]), html.Span("Pacientes por faixa de 10 p.p.", className="tiny")], className="card-h"),
                 dcc.Graph(id="g-dist", config=F.CFG)),
            card(html.Div([html.H3(["Fatores que mais pesam na coorte ", info("fatores")]), html.Span("Média do |SHAP|", className="tiny")], className="card-h"),
                 dcc.Graph(id="g-fat", config=F.CFG)),
        ], className="g2"),
    ]


def pg_tb(iid):
    r = d.imagem(iid)
    I = d.imagens()
    tm = d.tabela("tb_metrics")
    fontes = list(dict.fromkeys(x["model"] for x in d.tabela("tb_roc")))
    conf = lambda f: [{"real": real, "previsto": prev, "n": sum(1 for x in I if x["fonte"].startswith(f) and int(x["target"]) == i and (x["p_tb"] >= 0.5) == bool(j))}
                      for i, real in enumerate(["Sem achados", "Tuberculose"]) for j, prev in enumerate(["Sem achados", "Tuberculose"])]
    return [
        card(html.Div([html.Span("Radiografia", className="eyebrow"),
                       dcc.Dropdown(id="iid", options=[{"label": f"{x['iid']} · {d.fonte_curta(x)} · {x['label'].lower()}", "value": x["iid"]} for x in I],
                                    value=r["iid"], clearable=False, style={"minWidth": "320px"}),
                       html.Span(id="tb-desc", className="muted sm")], className="hrow")),
        card(html.Div(id="tb-dx", className="dx")),
        html.Div([
            card(html.Div([html.Div([html.P("Explicação visual · radiografia de tórax", className="eyebrow"), html.H3(["Onde o modelo olhou ", info("gradcam")])]),
                           seg("imode", [("over", "Sobreposição"), ("side", "Lado a lado"), ("orig", "Original")], "over")], className="card-h"),
                 html.P(id="tb-hint", className="hint"), html.Div(id="tb-vis"),
                 html.Div([html.Span("baixa relevância"), html.I(), html.Span("alta relevância")], className="scale")),
            card(html.Div(id="tb-side")),
        ], className="g2"),
        html.Div([html.H2("Desempenho do modelo por fonte"),
                  html.Span(f"AUC {d.nf(d.metrica('tb_metrics', 'Reportado no card (ensemble)', 'AUC-ROC'), 3)} informada pelo autor (ensemble de 3 redes) · aqui uma rede, 30 imagens por fonte", className="muted sm")], className="sec-h"),
        html.Div([
            card(html.H3(["Curva ROC ", info("roc")]), dcc.Graph(figure=F.roc([(f.split(" (")[0], [x for x in d.tabela("tb_roc") if x["model"] == f], d.metrica("tb_metrics", f, "AUC-ROC")) for f in fontes]), config=F.CFG, className="sq")),
            card(html.H3(["Matriz de confusão · Rahman ", info("matriz")]), matriz(conf("Rahman"), ("Sem achados", "Tuberculose"))),
            card(html.H3("Matriz de confusão · Montgomery"), matriz(conf("Montgomery"), ("Sem achados", "Tuberculose"))),
            card(html.H3(["Métricas: card do autor × fontes ", info("metricas")]), metricas(tm)),
        ], className="g2"),
    ]


def pg_tb_g():
    return [
        html.Div([html.Div([html.P("Exames de Imagem · tuberculose", className="eyebrow"), html.H2("Todas as radiografias", className="big-h")]),
                  html.Span("60 radiografias · 2 fontes · modelo pronto JRLR22/rt26", className="muted sm")], className="sec-h"),
        html.Div(id="tbands", className="bands"),
        card(html.Div(id="tab-rx", className="tbl-w")),
        card(html.H3(["Probabilidade por fonte e rótulo ", info("strip")]), dcc.Graph(id="strip", figure=F.faixa_rx(), config=F.CFG)),
    ]


def pg_meta(area):
    referencias = d.tabela("references")
    a = lambda t, u: html.A(t, href=u, target="_blank", rel="noopener")
    dl = lambda pares: html.Dl(sum([[html.Dt(k), html.Dd(v)] for k, v in pares], []), className="meta")
    def card_referencias(ids):
        linhas = [r for r in referencias if r["ref"] in ids]
        tabela = html.Table([
            html.Thead(html.Tr([html.Th(x) for x in ["Ref.", "Tipo", "Título", "Autoria", "Uso"]])),
            html.Tbody([
                html.Tr([
                    html.Td(r["ref"]), html.Td(r["tipo"]),
                    html.Td(a(r["titulo"], r["url"]) if r.get("url") else r["titulo"]),
                    html.Td(r["autoria"], className="sm"), html.Td(r["uso"], className="sm"),
                ]) for r in linhas
            ]),
        ])
        return card(html.H3("Referências"), html.Div(tabela, className="tbl-w"))

    if area == "cardio":
        return [
            html.Div([
                html.Div([html.P("Dados Clínicos", className="eyebrow"), html.H2("Metadados", className="big-h")]),
                html.Span("Origem dos dados e dos modelos clínicos", className="muted sm"),
            ], className="sec-h"),
            card(html.H3("Doença Coronariana"), dl([
                ("Base", a("xaitalk/heart-disease-cleveland", "https://huggingface.co/datasets/xaitalk/heart-disease-cleveland")),
                ("Origem", [a("UCI Heart Disease (Cleveland)", "https://archive.ics.uci.edu/dataset/45/heart+disease"), ", CC BY 4.0"]),
                ("Registros", "303, dos quais 297 sem valores ausentes"),
                ("Desfecho", "Estenose > 50% em artéria coronária na angiografia"),
                ("Classificação", [a("saiyko/heart-disease-onnx", "https://huggingface.co/saiyko/heart-disease-onnx"), " (Regressão Logística, ONNX). Random Forest e XGBoost"]),
                ("Regressão", "Alvo: FC máxima no esforço. Regressão linear, Random Forest e XGBoost, treinados aqui"),
                ("Não supervisionado", "K-means, agrupamento hierárquico e mistura gaussiana, 3 grupos, sem usar o desfecho"),
                ("Avaliação", "Validação cruzada de 5 partes para os modelos treinados aqui"),
                ("Explicação", "Bibliotecas SHAP (summary, force e dependence plot) e LIME (explanation plot)"),
            ])),
            card(html.H3("Dicionário de variáveis"), html.Div(html.Table([
                html.Thead(html.Tr([html.Th(x) for x in ["Coluna", "Nome", "Descrição", "Valores"]])),
                html.Tbody(
                    [html.Tr([
                        html.Td(html.Code(f)), html.Td(d.NOME[f]), html.Td(d.DESC[f]),
                        html.Td(", ".join(d.CAT[f].values()) if f in d.CAT else f"{d.RANGE[f][0]} a {d.RANGE[f][1]}{d.UN.get(f, '')}", className="sm"),
                    ]) for f in d.FEATS]
                    + [html.Tr([
                        html.Td(html.Code("target")), html.Td("Desfecho"),
                        html.Td("Doença coronariana confirmada na angiografia (estenose > 50%)."),
                        html.Td("0 sem doença, 1 com doença", className="sm"),
                    ])]
                ),
            ]), className="tbl-w")),
            card(html.H3("Importar dados novos"),
                 html.P("CSV com as 13 colunas da base (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal), nos códigos da UCI. Cada linha é avaliada ao vivo pelo modelo.", className="muted sm"),
                 dcc.Upload(html.Div(["Arraste um CSV aqui ou ", html.B("clique para escolher")]), id="upload", className="upload", accept=".csv"),
                 html.Div(id="imp-out")),
            card_referencias({"D1", "D2", "M1", "X1", "X2", "P1"}),
        ]

    return [
        html.Div([
            html.Div([html.P("Exames de Imagem", className="eyebrow"), html.H2("Metadados", className="big-h")]),
            html.Span("Origem das radiografias e do modelo de análise", className="muted sm"),
        ], className="sec-h"),
        card(html.H3("Tuberculose"), dl([
            ("Fonte de treino", [a("Tuberculosis (TB) Chest X-ray Database", "https://doi.org/10.1109/ACCESS.2020.3031384"), " (fonte do modelo)"]),
            ("Fonte 1", [a("realsudarshan/chest-xray-tb-pneumonia", "https://huggingface.co/datasets/realsudarshan/chest-xray-tb-pneumonia"), " (base Rahman), 30 imagens"]),
            ("Fonte 2", [a("Famatsu123/Montgomery", "https://huggingface.co/datasets/Famatsu123/Montgomery"), " (base Montgomery, com laudo), 30 imagens"]),
            ("Modelo", [a("JRLR22/rt26-models", "https://huggingface.co/JRLR22/rt26-models"), ", DenseNet121 normal × tuberculose"]),
            ("Explicação", "Grad-CAM na última camada convolucional"),
            ("Desempenho", "AUC 0,985 informada pelo autor (ensemble). Resultado medido por fonte neste painel"),
        ])),
        card_referencias({"M2", "D3", "D4", "D5", "X3"}),
    ]


# ---------------------------------------------------------------------------
# Roteamento e seleção do modelo: escolhe a página e mantém o modelo na sessão.
@app.callback(Output("content", "children"), Output("eyebrow", "children"), Output("vtitle", "children"), Output("ctrls", "style"),
              Output("nav-cardio", "className"), Output("nav-meta-cardio", "className"),
              Output("nav-tb", "className"), Output("nav-meta-imagem", "className"),
              Input("url", "pathname"), Input("perfil", "value"), Input("st-tarefa", "data"), State("st-pid", "data"), State("st-iid", "data"), State("st-modelo", "data"))
def rota(path, perfil, tarefa, pid, iid, mods):
    mods = mods or {}
    v = ROTAS.get(path or "/", "cardio")
    t = TITULOS[v]
    if v == "meta_cardio":
        page = pg_meta("cardio")
    elif v == "meta_imagem":
        page = pg_meta("imagem")
    elif v == "tb":
        page = pg_tb_g() if perfil == "gestao" else pg_tb(iid)
    else:
        page = pg_cardio_g(mods.get("classif")) if perfil == "gestao" else pg_cardio(pid, "classif", mods.get("classif"))
    titulo = t[2] if perfil == "gestao" and t[2] else t[1]
    if v == "cardio" and perfil != "gestao":
        titulo = "Risco de Doença Coronariana"
    meta = v.startswith("meta_")
    nav_cardio = "nav-link active" if v in ("cardio", "meta_cardio") else "nav-link"
    nav_tb = "nav-link active" if v in ("tb", "meta_imagem") else "nav-link"
    nav_meta_cardio = "nav-link nav-sub-link active" if v == "meta_cardio" else "nav-link nav-sub-link"
    nav_meta_imagem = "nav-link nav-sub-link active" if v == "meta_imagem" else "nav-link nav-sub-link"
    return (page, t[0], titulo, ({"display": "none"} if meta else {}),
            nav_cardio, nav_meta_cardio, nav_tb, nav_meta_imagem)


@app.callback(Output("st-modelo", "data"), Input("modelo", "value"), State("st-modelo", "data"), prevent_initial_call=True)
def guarda_modelo(m, mods):
    mods = dict(mods or {})
    if m in M.MODELOS["classif"] and mods.get("classif") != m:
        mods["classif"] = m
        return mods
    return no_update


@app.callback(Output("st-modelo", "data", allow_duplicate=True), Input("modelo-g", "value"), State("st-modelo", "data"), prevent_initial_call=True)
def guarda_modelo_g(m, mods):
    mods = dict(mods or {})
    if m in M.MODELOS["classif"] and mods.get("classif") != m:
        mods["classif"] = m
        return mods
    return no_update


# ---------------------------------------------------------------------------
# Análise individual: paciente selecionado, cenário hipotético, risco e curva por idade.

@app.callback(Output("st-pid", "data"), Input("pid", "value"), prevent_initial_call=True)
def guarda_pid(pid):
    return pid or no_update


@app.callback(Output({"t": "wn", "f": ALL}, "value"), Output({"t": "wc", "f": ALL}, "value"),
              Input("pid", "value"), Input("wi-reset", "n_clicks"), prevent_initial_call=True)
def restaura(pid, _):
    p = d.paciente(pid)
    return [float(p[o["id"]["f"]]) for o in ctx.outputs_list[0]], [int(p[o["id"]["f"]]) for o in ctx.outputs_list[1]]


def _cenario(pid, nums, cats, ins):
    p = d.paciente(pid)
    v = d.real(p)
    for o, x in zip(ins[0], nums):
        if x is not None:
            v[o["id"]["f"]] = float(x)
    for o, x in zip(ins[1], cats):
        if x is not None:
            v[o["id"]["f"]] = float(x)
    return p, v


def _bloco_resultado(tarefa, m, p, v, sim):
    if tarefa == "classif":
        r, r0 = M.prever("classif", m, v), M.prever("classif", m, d.real(p))
        return html.Div([html.Div([html.Span("Risco previsto", className="eyebrow"), info("risco")], className="hrow"),
                         html.Div(d.pct(r), className="big"), chip(r),
                         ([html.P(f"Risco com os dados originais do paciente: {d.pct(r0)}", className="risk-sim")
                           ] if sim else [])])
    if tarefa == "reg":
        r, real = M.prever("reg", m, v), float(p[M.REG_ALVO])
        return html.Div([html.Div([html.Span("FC máxima prevista", className="eyebrow"), info("reg")], className="hrow"),
                         html.Div(f"{d.nf(r)} bpm", className="big"),
                         html.Span(f"medida no teste: {d.nf(real)} bpm", className="chip b-info"),
                         html.P([f"Diferença entre previsto e medido: {'+' if r - real >= 0 else '−'}{d.nf(abs(r - real))} bpm.", html.Br(),
                                 "Abaixo do previsto pode indicar menor capacidade no esforço."], className="sm muted", style={"marginTop": "8px"})])
    g, pr = M.prever("nsup", m, v)
    perf = M.perfil_grupos(m)[g]
    return html.Div([html.Div([html.Span("Grupo do paciente", className="eyebrow"), info("grupo")], className="hrow"),
                     html.Div(f"Grupo {g + 1}", className="big"),
                     html.Span(f"{d.pct(100 * perf['doenca'])} com doença no grupo", className="chip " + d.faixa(100 * perf["doenca"])["cls"]),
                     html.P([f"{perf['n']} pacientes da base estão neste grupo. Certeza da atribuição: {d.pct(100 * pr[g])}.", html.Br(),
                             "O agrupamento não usa o desfecho. A proporção com doença serve só para interpretar o grupo."], className="sm muted", style={"marginTop": "8px"})])


@app.callback(Output("pt-desc", "children"), Output("risk-box", "children"), Output("sim-chip", "children"),
              Output("age-graph", "figure"), Output("idade-cap", "children"),
              Output({"t": "wl", "f": ALL}, "children"), Output({"t": "wl", "f": ALL}, "className"), Output({"t": "wp", "f": ALL}, "children"),
              Output("st-wi", "data"), Output("st-cen", "data"),
              Input({"t": "wn", "f": ALL}, "value"), Input({"t": "wc", "f": ALL}, "value"), Input("modelo", "value"), State("pid", "value"))
def atualiza(nums, cats, m, pid):
    tarefa = "classif"
    if m not in M.MODELOS[tarefa]:
        m = M.PADRAO[tarefa]
    p, v = _cenario(pid, nums, cats, ctx.inputs_list)
    sim = any(abs(v[f] - float(p[f])) > 1e-9 for f in d.FEATS)
    desc = [
        html.P([html.Span("Idade: ", className="detail-label"), f"{d.nf(p['age'])} anos"]),
        html.P([html.Span("Sexo: ", className="detail-label"), d.CAT["sex"][int(p["sex"])]]),
        html.P([html.Span("Sintomas: ", className="detail-label"), d.CAT["cp"][int(p["cp"])].lower()]),
        html.P([html.Span("Desfecho na Angiografia: ", className="detail-label"),
                html.B("Com doença" if int(p["target"]) else "Sem doença")]),
    ]
    idades = list(range(30, 81, 2))
    if tarefa == "nsup":
        fig, cap = F.vazio(), ""
    else:
        ys = M.prever_lote(tarefa, m, [{**v, "age": a} for a in idades])
        fig = F.curva_idade(idades, list(ys), v["age"], M.prever(tarefa, m, v), "reg" if tarefa == "reg" else "classif")
        cap = f"Modelo {M.nome(tarefa, m)} · demais variáveis mantidas como no {'cenário' if sim else 'paciente'}"
    labels = [d.val(o["id"]["f"], v[o["id"]["f"]]) for o in ctx.outputs_list[5]]
    cls = ["chg" if abs(v[o["id"]["f"]] - float(p[o["id"]["f"]])) > 1e-9 else "" for o in ctx.outputs_list[6]]
    pac = [f"paciente: {d.val(o['id']['f'], p[o['id']['f']])}" + (f" · {d.REF[o['id']['f']]}" if o["id"]["f"] in d.REF else "") for o in ctx.outputs_list[7]]
    return (desc, _bloco_resultado(tarefa, m, p, v, sim), (html.Span("cenário simulado", className="chip b-mod") if sim else None),
            fig, cap, labels, cls, pac, (v if sim else None), v)


# Explicabilidade individual: opções de visualização, fatores SHAP e interpretação textual.
@app.callback(Output("dep-f", "options"), Output("dep-f", "value"), Input("xai-card", "id"), State("dep-f", "value"))
def opcoes_dep(_, atual):
    cols = xai.colunas("classif")
    return [{"label": d.NOME[f], "value": f} for f in cols], (atual if atual in cols else ("oldpeak" if "oldpeak" in cols else cols[0]))


def _bloco_fatores_shap(tarefa, m, cen):
    positivos, negativos = xai.fatores_shap(tarefa, m, cen)
    maximo = max([abs(efeito) for _, _, efeito in positivos + negativos] or [1])

    def itens(lista, classe):
        return [
            html.Div([
                html.Div([
                    html.B(nome),
                    html.Span(f" {valor}", className="factor-value"),
                ], className="factor-name"),
                html.Div([
                    html.Div([
                        html.Div(className="factor-track"),
                        html.Div(className=f"factor-fill {classe}", style={"width": f"{max(18, 100 * abs(efeito) / maximo)}%"})
                    ], className="factor-bar"),
                    html.Span("↑ aumenta" if classe == "positive" else "↓ reduz", className=f"factor-direction {classe}")
                ], className="factor-bar-row")
            ], className="factor-item")
            for nome, valor, efeito in lista
        ]

    return html.Div([
        html.Div([
            html.Span("AUMENTAM O RISCO", className="factor-heading"),
            html.Div(itens(positivos, "positive"), className="factor-list"),
        ], className="factor-column"),
        html.Div([
            html.Span("REDUZEM O RISCO", className="factor-heading"),
            html.Div(itens(negativos, "negative"), className="factor-list"),
        ], className="factor-column"),
    ], className="factor-grid")


@app.callback(Output("xai", "options"), Output("xai", "value"), Output("xai-label", "children"),
              Input("modelo", "value"), State("xai", "value"))
def opcoes_xai(m, atual):
    if m == "rf":
        return [{"label": "Árvore de decisão", "value": "tree"}], "tree", "Visualização"
    ops = [{"label": "SHAP", "value": "shap"}, {"label": "LIME", "value": "lime"}]
    valor = atual if atual in [o["value"] for o in ops] else "shap"
    return ops, valor, "Método"


@app.callback(Output("xai-img", "src"), Output("xai-img", "className"), Output("xai-cap", "children"), Output("xai-foot", "children"), Output("xai-info", "children"),
              Output("shapv-box", "style"), Output("dep-box", "style"),
              Input("st-cen", "data"), Input("xai", "value"), Input("shapv", "value"), Input("dep-f", "value"), Input("modelo", "value"))
def explica(v, metodo, vis, dep, m):
    tarefa = "classif"
    if not v or m not in M.MODELOS[tarefa]:
        return no_update, no_update, no_update, no_update, no_update, no_update, no_update
    if m == "rf":
        metodo = "tree"
    cen = tuple(sorted((k, float(x)) for k, x in v.items()))
    grupo = M.prever("nsup", m, v)[0] if tarefa == "nsup" else None
    alvo = {"classif": "a probabilidade de doença", "reg": "a FC máxima prevista", "nsup": f"a chance de estar no Grupo {(grupo or 0) + 1}"}[tarefa]
    nome = M.nome(tarefa, m)
    sub = " (explicado por um modelo substituto que reproduz os grupos)" if tarefa == "nsup" else ""
    if metodo == "tree" and tarefa == "classif" and m == "rf":
        src = xai.decision_tree()
        cap = ""
        foot = "Leitura da árvore: comece no nó superior e siga as divisões da variável indicada. Os ramos à esquerda ou à direita representam diferentes faixas de cada característica. Cores mais fortes indicam predominância de uma classe. Esta é uma única árvore ilustrativa. O Random Forest combina muitas árvores, por isso o resultado final pode não seguir exatamente esta representação."
        return src, "xai-img wide", cap, html.P(foot, className="explanation xai-interpretation"), info("lime"), {"display": "none"}, {"display": "none"}
    if metodo == "lime":
        src = xai.lime_plot(tarefa, m, cen, grupo)
        cap = ""
        interpretacao = xai.interpretacao_lime(tarefa, m, cen, grupo)
        foot = f"Como interpretar: cada regra descreve uma condição encontrada para este paciente. Barras vermelhas aumentam {alvo}. Barras azuis reduzem essa estimativa. {interpretacao}"
        return src, "xai-img", cap, html.P(foot, className="explanation xai-interpretation"), info("lime"), {"display": "none"}, {"display": "none"}
    if vis == "force":
        src = xai.force(tarefa, m, cen, grupo)
        cap = ""
        interpretacao = xai.interpretacao_shap(tarefa, m, cen, "force")
        fatores = _bloco_fatores_shap(tarefa, m, cen)
        foot = [fatores, html.P(f"O gráfico mostra como as características do paciente alteraram a previsão em relação ao valor médio. {interpretacao}", className="explanation xai-interpretation")]
        k = "force"
    elif vis == "dep":
        src = xai.dependence(tarefa, m, dep or "oldpeak", grupo)
        cap = ""
        interpretacao = xai.interpretacao_shap(tarefa, m, cen, "dep", dep)
        foot = html.P(
            f"Cada ponto representa um paciente da base. O eixo horizontal mostra o valor da variável escolhida. O eixo vertical mostra quanto ela alterou a previsão em relação à média. A cor representa outra variável que interage com ela. {interpretacao} Tendências ascendentes indicam associação com maior contribuição ao risco. Não confirmam relação causal.",
            className="explanation xai-interpretation",
        )
        k = "dep"
    else:
        src = xai.summary(tarefa, m, grupo)
        cap = ""
        interpretacao = xai.interpretacao_shap(tarefa, m, cen, "summary")
        fatores = _bloco_fatores_shap(tarefa, m, cen)
        foot = [fatores, html.P(f"O gráfico mostra como as características do paciente influenciam a previsão. À direita estão as características que aumentaram o risco. À esquerda, as que reduziram. {interpretacao}", className="explanation xai-interpretation")]
        k = "summary"
    return src, ("xai-img wide" if k == "force" else "xai-img"), cap, foot, info(k), {}, ({} if vis == "dep" else {"display": "none"})


# Desempenho: alterna entre os gráficos e mantém a tabela de métricas sempre visível.
@app.callback(Output("perf", "children"), Output("perf-metrics", "children"), Input("modelo", "value"), Input("perf-view", "value"))
def desempenho(m, vis):
    if m not in M.MODELOS["classif"]:
        m = M.PADRAO["classif"]
    nome = M.nome("classif", m)
    r = M.metricas_classif(m)
    c = r["conf"]
    linhas = [
        ("AUC-ROC", "auc", "Capacidade de separar pacientes com e sem doença."),
        ("Acurácia", "acc", "Percentual total de classificações corretas."),
        ("Sensibilidade", "sens", "Percentual de pacientes com doença identificados corretamente."),
        ("Especificidade", "espec", "Percentual de pacientes sem doença identificados corretamente."),
        ("F1", "f1", "Equilíbrio entre identificar doentes e reduzir falsos alarmes."),
    ]
    conf = [
        {"real": "Com doença", "previsto": "Com doença", "n": c["vp"]},
        {"real": "Com doença", "previsto": "Sem doença", "n": c["fn"]},
        {"real": "Sem doença", "previsto": "Com doença", "n": c["fp"]},
        {"real": "Sem doença", "previsto": "Sem doença", "n": c["vn"]},
    ]
    visualizacoes = {
        "roc": html.Div([
            html.H3(["Curva ROC ", info("roc")]),
            html.Div([
                dcc.Graph(figure=F.roc([(nome, r["roc"], r["auc"])]), config=F.CFG, className="performance-plot"),
                html.P([
                    "A curva mostra se o modelo atribui riscos maiores aos pacientes que realmente têm doença. ",
                    f"A AUC deste modelo é {d.pct(100 * r['auc'], 1)}. ",
                    "Quanto mais próxima do canto superior esquerdo, melhor a separação. A AUC não representa a probabilidade clínica individual e depende da base utilizada.",
                ], className="performance-explanation"),
            ], className="performance-chart-layout"),
        ]),
        "calib": html.Div([
            html.H3(["Calibração ", info("calib")]),
            html.Div([
                dcc.Graph(figure=F.calibracao(r["p"], r["y"]), config=F.CFG, className="performance-plot"),
                html.P([
                    "Cada ponto agrupa pacientes com riscos previstos semelhantes. ",
                    "No eixo horizontal está o risco médio previsto pelo modelo. No eixo vertical está a proporção real de doença naquele grupo. ",
                    "Pontos próximos da linha diagonal indicam boa calibração. Desvios acima da linha sugerem subestimação. Desvios abaixo sugerem superestimação.",
                ], className="performance-explanation"),
            ], className="performance-chart-layout"),
        ]),
        "matriz": html.Div([
            html.H3(["Matriz de confusão ", info("matriz")]),
            html.Div([
                html.Div([
                    html.P("Corte em 50%", className="tiny"),
                    matriz(conf, ("Sem doença", "Com doença")),
                ], className="performance-matrix-plot"),
                html.P([
                    "VP identifica corretamente quem tem doença. FN deixa de identificar um doente. FP gera um alerta em quem não tem doença. VN identifica corretamente a ausência. ",
                    "O corte em 50% é uma escolha didática. Cortes menores podem encontrar mais casos, mas gerar mais falsos positivos.",
                ], className="performance-explanation"),
            ], className="performance-chart-layout"),
        ]),
    }
    metricas_fixadas = html.Div([
        html.H3(["Métricas ", info("metricas")]),
        html.Div([
            html.Div([
                html.Div("Métrica", className="performance-metric-name"),
                html.Div("Valor", className="performance-metric-value"),
                html.Div("O que indica", className="performance-metric-description"),
            ], className="performance-metric-row performance-metric-heading"),
            *[
                html.Div([
                    html.Div(label, className="performance-metric-name"),
                    html.Div(d.pct(100 * r[key], 1), className="performance-metric-value"),
                    html.Div(description, className="performance-metric-description"),
                ], className="performance-metric-row")
                for label, key, description in linhas
            ],
        ], className="performance-metric-list"),
        html.P(
            "As métricas não substituem a avaliação clínica, a validação externa e a revisão dos erros.",
            className="performance-metric-note",
        ),
    ])
    return visualizacoes.get(vis or "roc", visualizacoes["roc"]), metricas_fixadas


# Histórico de cenários: guarda simulações, mostra a tabela e permite exportação CSV.
@app.callback(Output("st-hist", "data"), Input("save", "n_clicks"), State("st-cen", "data"), State("pid", "value"), State("st-hist", "data"),
              State("modelo", "value"), prevent_initial_call=True)
def salva(n, v, pid, hist, m):
    if not n:
        return no_update
    tarefa = "classif"
    p = d.paciente(pid)
    v = v or d.real(p)
    mud = ", ".join(f"{d.NOME[f]}: {d.val(f, p[f])} → {d.val(f, v[f])}" for f in d.FEATS if abs(v[f] - float(p[f])) > 1e-9) or "valores originais"
    r = M.prever(tarefa, m, v)
    res = d.pct(r, 1) if tarefa == "classif" else (f"{d.nf(r)} bpm" if tarefa == "reg" else f"Grupo {r[0] + 1}")
    return (hist or []) + [{"n": len(hist or []) + 1, "pid": pid, "modelo": M.nome(tarefa, m), "mud": mud, "res": res}]


@app.callback(Output("hist-box", "children"), Output("export", "style"), Input("st-hist", "data"), Input("whatif", "id"))
def mostra_hist(hist, _):
    if not hist:
        return None, {"display": "none"}
    return html.Div(html.Table([html.Thead(html.Tr([html.Th(x) for x in ["#", "Paciente", "Modelo", "Mudanças", "Resultado"]])),
                                html.Tbody([html.Tr([html.Td(h["n"]), html.Td(h["pid"]), html.Td(h.get("modelo", "")), html.Td(h["mud"]), html.Td(h.get("res", ""), className="n")]) for h in hist])]),
                    className="tbl-w"), {}


@app.callback(Output("dl", "data"), Input("export", "n_clicks"), State("st-hist", "data"), prevent_initial_call=True)
def exporta(n, hist):
    if not n or not hist:
        return no_update
    q = lambda s: '"' + str(s).replace('"', '""') + '"'
    linhas = ["n;paciente;modelo;mudancas;resultado"] + [f"{h['n']};{h['pid']};{q(h.get('modelo', ''))};{q(h['mud'])};{q(h.get('res', ''))}" for h in hist or []]
    return dict(content="﻿" + "\n".join(linhas), filename="cenarios_healthexplainai.csv")


# ---------------------------------------------------------------------------
# Visão de gestão da cardiologia: filtros, lista de pacientes e gráficos da coorte.
@app.callback(Output("st-band", "data"), Output("st-more", "data"), Input({"t": "band", "k": ALL}, "n_clicks"), State("st-band", "data"), prevent_initial_call=True)
def filtra_faixa(cl, atual):
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update, no_update
    k = ctx.triggered_id["k"]
    return (None if atual == k else k), 25


@app.callback(Output("st-more", "data", allow_duplicate=True), Input("more", "n_clicks"), Input("busca", "value"), Input("sx", "value"), State("st-more", "data"), prevent_initial_call=True)
def mais(clicks, b, s, n):
    if ctx.triggered_id == "more":
        return (n or 25) + 25 if clicks else no_update
    return 25


def _bandas(itens, sel, tipo, rot, unid):
    cont = {"alto": 0, "mod": 0, "baixo": 0}
    for p in itens:
        cont[d.faixa(p)["k"]] += 1
    cor = {"alto": "var(--crit)", "mod": "var(--warn)", "baixo": "var(--ok)"}
    return [html.Button([chip({"alto": 80, "mod": 40, "baixo": 10}[k], t), html.Span(str(cont[k]), className="v num", style={"color": cor[k]}),
                         html.Span(f"{d.pct(100 * cont[k] / len(itens))} {unid} · clique para filtrar", className="tiny")],
                        id={"t": tipo, "k": k}, className="band" + (" on" if sel == k else ""), type="button") for k, t in rot]


@app.callback(Output("bands", "children"), Output("tab-pac", "children"), Output("n-lista", "children"), Output("more", "children"), Output("more-box", "style"),
              Output("g-desf", "figure"), Output("g-dist", "figure"), Output("g-fat", "figure"), Output("g-cap", "children"), Output("pop-cap", "children"),
              Input("busca", "value"), Input("sx", "value"), Input("st-band", "data"), Input("st-more", "data"), Input("modelo-g", "value"), State("st-tarefa", "data"))
def lista(q, sx, band, more, m, tarefa):
    if tarefa != "classif" or m not in M.MODELOS["classif"]:
        m = M.PADRAO["classif"]
    P = d.pacientes()
    risco = M.risco_todos(m)
    ex = xai.valores_base("classif", m)
    top = {pid: M.FEATS[int(np.argmax(np.abs(ex.values[i])))] for i, pid in enumerate(M.base()[2])}
    peso = dict(zip(M.FEATS, np.abs(ex.values).mean(axis=0)))
    q = (q or "").strip().upper()
    L = [r for r in P if (not band or d.faixa(risco[r["pid"]])["k"] == band) and (sx in (None, "todos") or str(int(r["sex"])) == sx) and (not q or q in r["pid"])]
    L.sort(key=lambda r: -risco[r["pid"]])
    rows = [html.Tr([html.Td(chip(risco[r["pid"]], d.pct(risco[r["pid"]]))), html.Td(html.B(r["pid"])), html.Td(d.nf(r["age"]), className="n"),
                     html.Td("M" if int(r["sex"]) else "F"), html.Td(d.CAT["cp"][int(r["cp"])]), html.Td(d.nf(r["thalach"]), className="n"),
                     html.Td(d.nf(r["oldpeak"], 1), className="n"), html.Td("Com doença" if int(r["target"]) else "Sem doença"),
                     html.Td(f"{d.NOME[top[r['pid']]]} ({d.val(top[r['pid']], r[top[r['pid']]])})")],
                    id={"t": "row-pid", "pid": r["pid"]}, n_clicks=0, className="clk") for r in L[:more or 25]]
    tab = html.Table([html.Thead(html.Tr([html.Th(x) for x in ["Risco ↓", "Paciente", "Idade", "Sexo", "Dor no peito", "FC máx.", "Depressão ST", "Desfecho", "Fator que mais pesa"]])), html.Tbody(rows)])
    resto = len(L) - (more or 25)
    bands = _bandas(list(risco.values()), band, "band", [("alto", "Alto risco"), ("mod", "Risco moderado"), ("baixo", "Baixo risco")], "dos pacientes")
    nome = M.nome("classif", m)
    dn = sum(int(r["target"]) for r in P)
    cap = f"{len(P)} pacientes · {dn} com doença na angiografia · modelo: {nome}"
    pop = f"Risco previsto por {nome} em toda a base" + (" (a lista usa sempre um modelo de classificação)" if tarefa != "classif" else "")
    return (bands, tab, f"{len(L)} paciente(s)", f"Mostrar mais 25 de {resto}", ({"justifyContent": "center"} if resto > 0 else {"display": "none"}),
            F.desfecho_faixa(P, risco), F.distribuicao(list(risco.values())), F.fatores(peso), cap, pop)


@app.callback(Output("st-pid", "data", allow_duplicate=True), Output("perfil", "value", allow_duplicate=True), Output("url", "pathname", allow_duplicate=True),
              Input({"t": "row-pid", "pid": ALL}, "n_clicks"), prevent_initial_call=True)
def abre_paciente(cl):
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update, no_update, no_update
    return ctx.triggered_id["pid"], "assist", "/"


# ---------------------------------------------------------------------------
# Exames de imagem: previsão, visualização Grad-CAM e navegação pelas radiografias.
@app.callback(Output("st-iid", "data", allow_duplicate=True), Input("iid", "value"), prevent_initial_call=True)
def guarda_iid(iid):
    return iid or no_update


@app.callback(Output("tb-desc", "children"), Output("tb-dx", "children"), Output("tb-hint", "children"), Output("tb-vis", "children"), Output("tb-side", "children"),
              Input("iid", "value"), Input("imode", "value"))
def tb_mostra(iid, modo):
    r = d.imagem(iid)
    p = r["p_tb"] * 100
    tb, ext = p >= 50, r["fonte"].startswith("Montgomery")
    ok = tb == (int(r["target"]) == 1)
    desc = r["fonte"] + (f" · {'masculino' if r.get('sex') == 'M' else 'feminino'}" if r.get("sex") else "") + (f" · {r['age']} anos" if r.get("age") else "")
    dx = [html.Div([html.P("Achado sugerido pelo modelo", className="eyebrow"), html.Div("Tuberculose" if tb else "Sem achados", className="v"), chip(p, "Sugere tuberculose" if tb else "Sem alteração")]),
          html.Div([html.Div([html.P("Probabilidade de tuberculose", className="eyebrow"), info("probs")], className="hrow"), html.Div(d.pct(p, 1), className="v num"), html.P("corte em 50%", className="sm muted")]),
          html.Div([html.P("Rótulo da base", className="eyebrow"), html.Div(r["label"], className="v v-sm"), chip(0, "A previsão coincide", "b-baixo") if ok else chip(0, "A previsão não coincide", "b-alto")]),
          html.Div([html.Div([html.P("Fonte", className="eyebrow"), info("fonte")], className="hrow"), html.Div(d.fonte_curta(r), className="v v-sm"),
                    html.Span("externa ao treino" if ext else "mesma origem do treino", className="chip " + ("b-mod" if ext else "b-info"))])]
    hint = ["O Grad-CAM mostra ", html.B("onde"), " a rede olhou para decidir sobre tuberculose. Aqui a atenção se concentrou no ", html.B(r["foco"]), "."]
    if ext:
        hint.append(" Esta imagem é de fonte externa: compare o mapa com o laudo ao lado.")
    if modo == "side":
        vis = html.Div([html.Figure([html.Div(html.Img(src=r["img"], alt="Radiografia original"), className="cxr"), html.Figcaption("Original")]),
                        html.Figure([html.Div(html.Img(src=r["cam"], alt="Mapa Grad-CAM"), className="cxr"), html.Figcaption("Grad-CAM")])], className="cxr2")
    elif modo == "orig":
        vis = html.Div(html.Img(src=r["img"], alt="Radiografia original"), className="cxr")
    else:
        vis = html.Div([html.Div([html.Img(src=r["img"], alt="Radiografia"), html.Img(src=r["cam"], id="ov", alt="Mapa Grad-CAM sobreposto", style={"opacity": 0.85})], className="cxr"),
                        html.Label("Opacidade do mapa", className="sm", htmlFor="op"),
                        dcc.Slider(id="op", min=0, max=1, step=0.05, value=0.85, marks=None, updatemode="drag")])
    barra = lambda lab, w, cor: [html.Span(lab), html.Span(html.Span(style={"width": f"{w}%", "background": cor}), className="tr"), html.Span(d.pct(w, 1), className="v")]
    side = [html.Div([html.P("Probabilidades", className="eyebrow"), info("probs")], className="hrow"),
            html.Div(barra("Tuberculose", p, F.VERM) + barra("Sem achados", 100 - p, F.AZUL), className="hb"),
            html.P("Laudo do radiologista", className="eyebrow mt"),
            *([html.P(f"“{r['laudo']}”", className="laudo"), html.P("Texto original da base Montgomery, em inglês.", className="tiny")] if r.get("laudo")
              else [html.P("A fonte Rahman não traz laudo, só o rótulo da imagem.", className="sm muted")]),
            html.P("Metadados e rastreabilidade", className="eyebrow mt"),
            html.Dl(sum([[html.Dt(k), html.Dd(v)] for k, v in [
                ("Imagem", r["iid"]), ("Arquivo", html.A(r["arquivo"], href=r["source_url"], target="_blank") if r.get("source_url") else r["arquivo"]),
                ("Sexo", {"M": "Masculino", "F": "Feminino"}.get(r.get("sex"), "Não informado")), ("Idade", f"{r['age']} anos" if r.get("age") else "Não informada"),
                ("Modelo", "JRLR22/rt26 · DenseNet121"), ("Entrada", "224×224, normalização ImageNet")]], []), className="meta")]
    return desc, dx, hint, vis, side


POPUP = """function(n){
    if(!n){return window.dash_clientside.no_update;}
    var w = 600, h = Math.min(screen.availHeight - 40, 920), left = Math.max(0, screen.availWidth - w - 20);
    var win = window.open('%s', '%s', 'popup=yes,width=' + w + ',height=' + h + ',left=' + left + ',top=20');
    if(win){ win.focus(); return ''; }
    return 'O navegador bloqueou a janela: libere pop-ups para este site.';
}"""
app.clientside_callback(POPUP % ("https://www.openevidence.com/", "openevidence"), Output("ext-oe", "title"), Input("ext-oe", "n_clicks"), prevent_initial_call=True)
app.clientside_callback(POPUP % ("https://www.uptodate.com/", "uptodate"), Output("ext-utd", "title"), Input("ext-utd", "n_clicks"), prevent_initial_call=True)


app.clientside_callback("function(v){return {opacity: v};}", Output("ov", "style"), Input("op", "value"), prevent_initial_call=True)


@app.callback(Output("st-tband", "data"), Input({"t": "tband", "k": ALL}, "n_clicks"), State("st-tband", "data"), prevent_initial_call=True)
def filtra_tfaixa(cl, atual):
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update
    k = ctx.triggered_id["k"]
    return None if atual == k else k


@app.callback(Output("tbands", "children"), Output("tab-rx", "children"), Input("st-tband", "data"), Input("tab-rx", "id"))
def lista_rx(band, _):
    I = sorted(d.imagens(), key=lambda r: -r["p_tb"])
    L = [r for r in I if not band or d.faixa(r["p_tb"] * 100)["k"] == band]
    rows = [html.Tr([html.Td(html.Img(src=r["img"], className="thumb", alt="")), html.Td(chip(r["p_tb"] * 100, d.pct(r["p_tb"] * 100, 1))), html.Td(html.B(r["iid"])),
                     html.Td(d.fonte_curta(r)), html.Td(r["label"]), html.Td("✓ coincide" if (r["p_tb"] >= 0.5) == (int(r["target"]) == 1) else "✗ não coincide"),
                     html.Td(r["foco"], className="sm")], id={"t": "row-iid", "iid": r["iid"]}, n_clicks=0, className="clk") for r in L]
    tab = html.Table([html.Thead(html.Tr([html.Th(x) for x in ["Imagem", "Probabilidade ↓", "ID", "Fonte", "Rótulo da base", "Previsão", "Onde o modelo olhou"]])), html.Tbody(rows)])
    return _bandas([r["p_tb"] * 100 for r in I], band, "tband", [("alto", "Alerta"), ("mod", "Intermediário"), ("baixo", "Baixa probabilidade")], "das radiografias"), tab


@app.callback(Output("st-iid", "data", allow_duplicate=True), Output("perfil", "value", allow_duplicate=True), Output("url", "pathname", allow_duplicate=True),
              Input({"t": "row-iid", "iid": ALL}, "n_clicks"), Input("strip", "clickData"), prevent_initial_call=True)
def abre_rx(cl, click):
    if ctx.triggered_id == "strip":
        if not click:
            return no_update, no_update, no_update
        return click["points"][0]["customdata"][0], "assist", "/imagem"
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update, no_update, no_update
    return ctx.triggered_id["iid"], "assist", "/imagem"


# ---------------------------------------------------------------------------
# Metadados: validação e avaliação de arquivos CSV enviados pelo usuário.
@app.callback(Output("imp-out", "children"), Input("upload", "contents"), State("upload", "filename"), prevent_initial_call=True)
def importa(conteudo, nome):
    import csv
    texto = base64.b64decode(conteudo.split(",", 1)[1]).decode("utf-8-sig", errors="replace")
    sep = ";" if texto.splitlines()[0].count(";") > texto.splitlines()[0].count(",") else ","
    rd = list(csv.DictReader(io.StringIO(texto), delimiter=sep))
    cab = [c.strip().lower() for c in (rd[0].keys() if rd else [])]
    falta = [f for f in d.FEATS if f not in cab]
    if falta:
        return html.P(f"Faltam colunas: {', '.join(falta)}.", className="warn-t")
    linhas = []
    for i, row in enumerate(rd[:200]):
        row = {k.strip().lower(): v for k, v in row.items()}
        try:
            v = {f: float(str(row[f]).replace(",", ".")) for f in d.FEATS}
            linhas.append((i + 1, v, d.risco(v)))
        except Exception:
            continue
    return [html.P(f"{nome}: {len(linhas)} registro(s) avaliados pelo modelo.", className="sm"),
            html.Div(html.Table([html.Thead(html.Tr([html.Th(x) for x in ["Linha", "Idade", "Sexo", "Risco"]])),
                                 html.Tbody([html.Tr([html.Td(i), html.Td(d.nf(v["age"]), className="n"), html.Td("M" if v["sex"] else "F"), html.Td(chip(r, d.pct(r, 1)))]) for i, v, r in linhas])]), className="tbl-w")]


# ---------------------------------------------------------------------------
# Assistente conversacional: contexto da página, sugestões e histórico do chat.
CHIPS = {"cardio": lambda c: [f"Por que o risco do paciente {c.get('pid')} está nesse nível?", "O que os pacientes semelhantes indicam?", "Quais as limitações desta predição?", "Explique como para um paciente"],
         "gestao": lambda c: ["Quais fatores mais pesam na população?", "O modelo é confiável para priorizar pacientes?", "Resuma a situação em 3 linhas"],
         "tb": lambda c: ["O que o mapa Grad-CAM mostra nesta radiografia?", "Devo confiar nesta explicação?", "Compare a previsão com o laudo"],
         "tbg": lambda c: ["O modelo acerta nas imagens da fonte Montgomery?", "Por que o desempenho muda entre as fontes?"],
         "meta_cardio": lambda c: ["De onde vêm os dados de cardiologia?", "Quais modelos clínicos são usados e quem os publicou?"],
         "meta_imagem": lambda c: ["De onde vêm as radiografias?", "Qual modelo analisa as imagens e como foi explicado?"]}


def _ctx(path, perfil, pid, iid, wi, tarefa=None, modelo=None):
    return {"view": ROTAS.get(path or "/", "cardio"), "perfil": perfil, "pid": pid, "iid": iid, "wi": wi, "tarefa": tarefa or "classif", "modelo": modelo}


def _chave(c):
    if c["view"] in ("meta_cardio", "meta_imagem"):
        return c["view"]
    if c["view"] == "tb":
        return "tbg" if c["perfil"] == "gestao" else "tb"
    return "gestao" if c["perfil"] == "gestao" else "cardio"


@app.callback(Output("chat-modal", "is_open"), Output("chips", "children"), Output("chat-ctx", "children"), Output("chat-off", "children"),
              Input("open-chat", "n_clicks"), State("url", "pathname"), State("perfil", "value"), State("st-pid", "data"), State("st-iid", "data"), State("st-wi", "data"),
              prevent_initial_call=True)
def abre_chat(_, path, perfil, pid, iid, wi):
    c = _ctx(path, perfil, pid, iid, wi)
    chips = [html.Button(t, id={"t": "chip", "q": t}, n_clicks=0, type="button") for t in CHIPS[_chave(c)](c)]
    rot = {
        "tb": f"Radiografia {iid}",
        "meta_cardio": "Metadados de Dados Clínicos",
        "meta_imagem": "Metadados de Exames de Imagem",
    }.get(c["view"], "Todos os pacientes" if perfil == "gestao" else f"Paciente {pid}{' · cenário simulado' if wi else ''}")
    off = None if A.disponivel() else "Para o Claude responder, defina a variável de ambiente ANTHROPIC_API_KEY no servidor (veja o README)."
    return True, chips, rot, off


def _log(hist):
    if not hist:
        return html.P("Pergunte sobre o paciente ou a radiografia na tela, sobre a população ou sobre o desempenho dos modelos.", className="empty")
    return [html.Div(html.Div(dcc.Markdown(m["content"]) if m["role"] == "assistant" else m["content"], className="bub"), className="msg " + ("a" if m["role"] == "assistant" else "u")) for m in hist]


@app.callback(Output("st-chat", "data"), Output("q", "value"),
              Input("send", "n_clicks"), Input({"t": "chip", "q": ALL}, "n_clicks"), Input("chat-new", "n_clicks"),
              State("q", "value"), State("st-chat", "data"), State("url", "pathname"), State("perfil", "value"), State("st-pid", "data"), State("st-iid", "data"), State("st-wi", "data"),
              State("st-tarefa", "data"), State("st-modelo", "data"), prevent_initial_call=True)
def conversa(_, chips, novo, q, hist, path, perfil, pid, iid, wi, tarefa, mods):
    modelo = (mods or {}).get(tarefa or "classif")
    t = ctx.triggered_id
    if t == "chat-new":
        return [], ""
    if isinstance(t, dict):
        if not ctx.triggered[0]["value"]:
            return no_update, no_update
        q = t["q"]
    q = (q or "").strip()
    if not q:
        return no_update, no_update
    hist = list(hist or [])
    if not A.disponivel():
        return hist + [{"role": "user", "content": q}, {"role": "assistant", "content": "O Claude não está configurado neste servidor. Defina ANTHROPIC_API_KEY e reinicie o app."}], ""
    try:
        resp = A.perguntar(hist, q, _ctx(path, perfil, pid, iid, wi, tarefa, modelo))
    except Exception as e:
        resp = f"Não consegui responder agora ({type(e).__name__})."
    resp = resp.replace(" — ", ", ").replace("—", ",")
    return hist + [{"role": "user", "content": q}, {"role": "assistant", "content": resp}], ""


@app.callback(Output("chat-log", "children"), Input("st-chat", "data"))
def mostra_chat(hist):
    return _log(hist)


# Pré-aquece SHAP em segundo plano para reduzir a espera pela primeira explicação.
threading.Thread(target=xai.aquecer, daemon=True).start()


def main():
    """Ponto de entrada para iniciar o dashboard pelo terminal."""
    dashboard.run()


if __name__ == "__main__":
    main()
