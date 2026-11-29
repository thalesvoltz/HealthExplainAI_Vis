"""Metadados: validação e avaliação de arquivos CSV enviados pelo usuário."""
import base64
import csv
import io

from dash import Input, Output, State, html

from hev.callbacks.base import GrupoCallbacks
from hev.dominio import variaveis as V
from hev.dominio.formatacao import Formatador as fmt


class CallbacksMetadados(GrupoCallbacks):

    MAX_LINHAS = 200

    def registrar(self):
        self.app.callback(Output("imp-out", "children"), Input("upload", "contents"), State("upload", "filename"), prevent_initial_call=True)(self.importa)

    def importa(self, conteudo, nome):
        if not conteudo:
            return None
        texto = base64.b64decode(conteudo.split(",", 1)[1]).decode("utf-8-sig", errors="replace")
        primeira = texto.splitlines()[0] if texto.strip() else ""
        sep = ";" if primeira.count(";") > primeira.count(",") else ","
        registros = list(csv.DictReader(io.StringIO(texto), delimiter=sep))
        cabecalho = [c.strip().lower() for c in (registros[0].keys() if registros else [])]
        falta = [f for f in V.FEATS if f not in cabecalho]
        if falta:
            return html.P(f"Faltam colunas: {', '.join(falta)}.", className="warn-t")
        linhas = []
        for i, row in enumerate(registros[:self.MAX_LINHAS]):
            row = {k.strip().lower(): v for k, v in row.items() if k}
            try:
                v = {f: float(str(row[f]).replace(",", ".")) for f in V.FEATS}
            except (KeyError, TypeError, ValueError):
                continue
            linhas.append((i + 1, v, self.s.onnx.risco(v)))
        corpo = [html.Tr([html.Td(i), html.Td(fmt.nf(v["age"]), className="n"), html.Td("M" if v["sex"] else "F"), html.Td(self.c.chip(r, fmt.pct(r, 1)))])
                 for i, v, r in linhas]
        return [html.P(f"{nome}: {len(linhas)} registro(s) avaliados pelo modelo.", className="sm"),
                html.Div(html.Table([html.Thead(html.Tr([html.Th(x) for x in ["Linha", "Idade", "Sexo", "Risco"]])), html.Tbody(corpo)]), className="tbl-w")]
