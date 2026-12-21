"""Dados clínicos, visão de gestão: filtros, lista de pacientes e gráficos da coorte."""
from dash import ALL, Input, Output, State, ctx, html, no_update

from hev.callbacks.base import GrupoCallbacks
from hev.dominio import variaveis as V
from hev.dominio.formatacao import FaixaRisco
from hev.dominio.formatacao import Formatador as fmt


class CallbacksGestao(GrupoCallbacks):

    PAGINA = 25
    CABECALHO = ["Risco ↓", "Paciente", "Idade", "Sexo", "Dor no peito", "FC máx.", "Depressão ST", "Desfecho", "Fator que mais pesa"]

    def registrar(self):
        app = self.app
        app.callback(Output("st-band", "data"), Output("st-more", "data"), Input({"t": "band", "k": ALL}, "n_clicks"), State("st-band", "data"),
                     prevent_initial_call=True)(self.filtra_faixa)
        app.callback(Output("st-more", "data", allow_duplicate=True), Input("more", "n_clicks"), Input("busca", "value"), Input("sx", "value"),
                     State("st-more", "data"), prevent_initial_call=True)(self.mostrar_mais)
        app.callback(Output("bands", "children"), Output("tab-pac", "children"), Output("n-lista", "children"), Output("more", "children"), Output("more-box", "style"),
                     Output("g-desf", "figure"), Output("g-fat", "src"), Output("g-fat-txt", "children"), Output("pop-cap", "children"),
                     Input("busca", "value"), Input("sx", "value"), Input("st-band", "data"), Input("st-more", "data"), Input("modelo-g", "value"))(self.lista)
        app.callback(Output("g-metricas", "children"), Input("modelo-g", "value"))(self.metricas)
        app.callback(Output("g-desf-txt", "children"), Input("modelo-g", "value"))(self.explica_desfecho)
        app.callback(Output("st-pid", "data", allow_duplicate=True), Output("perfil", "value", allow_duplicate=True), Output("url", "pathname", allow_duplicate=True),
                     Input({"t": "row-pid", "pid": ALL}, "n_clicks"), prevent_initial_call=True)(self.abre_paciente)

    def filtra_faixa(self, _, atual):
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update, no_update
        k = ctx.triggered_id["k"]
        return (None if atual == k else k), self.PAGINA

    def mostrar_mais(self, cliques, _busca, _sexo, n):
        if ctx.triggered_id == "more":
            return (n or self.PAGINA) + self.PAGINA if cliques else no_update
        return self.PAGINA

    def lista(self, busca, sexo, faixa, quantos, m):
        repo, reg, F = self.s.repo, self.s.registro, self.s.figuras
        m = reg.valida(m)
        quantos = quantos or self.PAGINA
        P = repo.pacientes()
        risco = reg.risco_todos(m)
        principal = self.s.shap.fator_principal(m)
        busca = (busca or "").strip().upper()
        L = [r for r in P if (not faixa or FaixaRisco.de(risco[r["pid"]]).k == faixa)
             and (sexo in (None, "todos") or str(int(r["sex"])) == sexo) and (not busca or busca in r["pid"])]
        L.sort(key=lambda r: -risco[r["pid"]])

        def linha(r):
            f = principal[r["pid"]]
            return html.Tr([html.Td(self.c.chip(risco[r["pid"]], fmt.pct(risco[r["pid"]]))), html.Td(html.B(r["pid"])), html.Td(fmt.nf(r["age"]), className="n"),
                            html.Td("M" if int(r["sex"]) else "F"), html.Td(V.CAT["cp"][int(r["cp"])]), html.Td(fmt.nf(r["thalach"]), className="n"),
                            html.Td(fmt.nf(r["oldpeak"], 1), className="n"), html.Td("Com doença" if int(r["target"]) else "Sem doença"),
                            html.Td(f"{V.NOME[f]} ({fmt.val(f, r[f])})")],
                           id={"t": "row-pid", "pid": r["pid"]}, n_clicks=0, className="clk")

        tabela = html.Table([html.Thead(html.Tr([html.Th(x) for x in self.CABECALHO])), html.Tbody([linha(r) for r in L[:quantos]])])
        resto = len(L) - quantos
        bandas = self.c.bandas(list(risco.values()), faixa, "band", [("alto", "Alto risco"), ("mod", "Risco moderado"), ("baixo", "Baixo risco")], "dos pacientes")
        return (bandas, tabela, f"{len(L)} paciente(s)", f"Mostrar mais {self.PAGINA} de {resto}",
                ({"justifyContent": "center"} if resto > 0 else {"display": "none"}),
                F.desfecho_faixa(P, risco), self.s.shap.summary(m), self._explica_summary(m),
                f"Risco previsto por {reg.nome(m)} em toda a base")

    def _explica_summary(self, m):
        """'Como interpretar' do summary plot, como na visão assistencial, com as variáveis que mais pesam no modelo escolhido."""
        reg = self.s.registro
        pesos = sorted(self.s.shap.peso_medio(m).items(), key=lambda x: -x[1])[:3]
        nomes = [V.NOME[f] for f, _ in pesos]
        lista = f"{', '.join(nomes[:-1])} e {nomes[-1]}" if len(nomes) > 1 else "".join(nomes)
        return html.P([html.B("Como interpretar: "),
                       "cada linha é uma variável e cada ponto é um paciente da base. A posição do ponto mostra quanto aquela variável mudou o risco "
                       "previsto para aquele paciente: à direita aumentou, à esquerda reduziu (0,1 corresponde a 10 pontos percentuais). "
                       "A cor mostra o valor da variável: vermelho para valores altos e azul para valores baixos. Assim, pontos vermelhos à direita indicam "
                       "que valores altos daquela variável levaram o modelo a prever mais risco. As variáveis estão em ordem de peso, e as que mais pesam "
                       f"{'na' if reg.raiz(m) == 'lr' else 'no'} {reg.nome(m)} são {lista}. O gráfico mostra associação no modelo, não causa clínica."],
                      className="explanation xai-interpretation")

    def explica_desfecho(self, m):
        """Explicação em linguagem simples do gráfico 'Desfecho por Faixa de Risco', com os números do modelo escolhido."""
        reg = self.s.registro
        risco = reg.risco_todos(m)
        P = self.s.repo.pacientes()
        conta = {}
        for k in ("alto", "mod", "baixo"):
            g = [r for r in P if FaixaRisco.de(risco[r["pid"]]).k == k]
            conta[k] = (len(g), sum(int(r["target"]) for r in g))

        def em_10(n, d):
            return round(10 * d / n) if n else 0

        def proporcao(n, d):
            x = em_10(n, d)
            return "praticamente todos" if x >= 10 else "quase nenhum" if x <= 0 else f"cerca de {x} em cada 10"

        tinham = lambda d: f"{d} {'tinha' if d == 1 else 'tinham'}"

        def item(cor, classe, texto):
            return html.Li([html.B(cor, className=f"desf-cor {classe}"), " ", texto])

        n, d = conta["alto"]
        x = em_10(n, d)
        leitura = ("quando o modelo diz vermelho, quase sempre acerta." if x >= 9 else
                   "quando o modelo diz vermelho, acerta na maioria das vezes." if x >= 7 else
                   "o vermelho erra com frequência: muitos desses pacientes não tinham a doença.")
        itens = [item(f"Vermelho, {n} pacientes:", "c-alto", f"{tinham(d)} a doença confirmada no exame, {proporcao(n, d)}. Ou seja, {leitura}")]
        n, d = conta["mod"]
        x = em_10(n, d)
        itens.append(item(f"Amarelo, {n} pacientes:", "c-mod",
                          f"{tinham(d)} a doença, {proporcao(n, d)}. Aqui o modelo fica em cima do muro: "
                          "olhando só o risco, não dá para saber quem está doente."))
        n, d = conta["baixo"]
        itens.append(item(f"Verde, {n} pacientes:", "c-baixo",
                          (f"{tinham(d)} a doença mesmo assim. {'É um doente' if d == 1 else 'São doentes'} que o modelo classificou como baixo risco e que {'poderia' if d == 1 else 'poderiam'} "
                           f"deixar de ser {'investigado' if d == 1 else 'investigados'}. Este é o número que mais merece atenção.") if d else
                          "nenhum tinha a doença. O verde não deixou passar nenhum doente."))
        return [html.P("Este gráfico mostra se as cores acertam. Para cada cor, conferimos no exame de referência (a angiografia) "
                       "quantos pacientes tinham a doença de verdade."), html.Ul(itens)]

    def metricas(self, m):
        reg = self.s.registro
        r = reg.metricas(m)
        selo = html.Span("Calibragem personalizada", className="chip b-mod") if reg.personalizado else html.Span("Configuração padrão", className="chip b-info")
        nota = html.P(selo, className="tiny cal-resumo")
        return self.c.metricas_desempenho(r, nota)

    def abre_paciente(self, _):
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            return no_update, no_update, no_update
        return ctx.triggered_id["pid"], "assist", "/"
