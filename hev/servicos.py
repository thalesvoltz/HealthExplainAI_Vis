"""Monta e guarda todos os serviços da aplicação (injeção de dependências manual)."""
import time
from dataclasses import dataclass

from hev.assistente.agente import AssistenteClaude
from hev.config import Configuracao
from hev.dados.repositorio import RepositorioDados
from hev.modelos.onnx_cardio import ModeloOnnxCardio
from hev.modelos.registro import RegistroModelos
from hev.ui.componentes import Componentes
from hev.ui.figuras import FabricaFiguras
from hev.xai.lime_servico import ServicoLime
from hev.xai.render import RenderizadorPng
from hev.xai.shap_servico import ServicoShap


@dataclass
class Servicos:
    repo: RepositorioDados
    onnx: ModeloOnnxCardio
    registro: RegistroModelos
    shap: ServicoShap
    lime: ServicoLime
    assistente: AssistenteClaude
    figuras: FabricaFiguras
    componentes: Componentes

    @classmethod
    def criar(cls, config: Configuracao) -> "Servicos":
        repo = RepositorioDados(config.dir_dados)
        onnx = ModeloOnnxCardio(config.arquivo_onnx)
        registro = RegistroModelos(repo, onnx, config.dir_cache_modelos)
        figuras = FabricaFiguras(repo)
        render = RenderizadorPng()  # compartilhado: SHAP e LIME desenham com o mesmo pyplot
        return cls(
            repo=repo,
            onnx=onnx,
            registro=registro,
            shap=ServicoShap(registro, render, config.dir_cache, figuras),
            lime=ServicoLime(registro, render),
            assistente=AssistenteClaude(repo, registro, onnx),
            figuras=figuras,
            componentes=Componentes(),
        )

    def aquecer(self):
        """Treina os modelos e calcula o que a primeira tela usa, começando pelo modelo padrão.

        Roda numa thread em segundo plano; se a tela pedir algo que ainda está sendo calculado,
        a requisição espera esse cálculo terminar em vez de repetir o trabalho.
        """
        inicio = time.perf_counter()
        p = self.repo.pacientes()[0]
        cenario = tuple(sorted(self.repo.valores(p).items()))
        for m in self.registro.NOMES:
            try:
                self.registro.metricas(m)
                mp = self.registro.chave_paciente(m, p["pid"])  # modelo que a tela usa para este paciente
                self.registro.risco_todos(m)
                self.shap.valores_base(m)
                self.shap.fator_principal(m)
                self.shap.summary(m)
                self.shap.importancia(m)
                self.shap.local(mp, cenario)
                self.lime.explicar(mp, cenario)
                if self.registro.instancia(m).mostra_arvore:
                    self.shap.arvore(mp, cenario)
            except Exception as exc:  # não impede o app de funcionar
                print(f"Aviso: falha ao pré-calcular o modelo {m}: {exc}")
        print(f"Modelos prontos em {time.perf_counter() - inicio:.1f}s.")
        # Depois do essencial, desenha os dependence plots (13 variáveis × 3 modelos), um de cada vez.
        for m in self.registro.NOMES:
            for f in self.shap.VARIAVEIS:
                try:
                    self.shap.dependence(m, f)
                except Exception as exc:
                    print(f"Aviso: dependence plot {m}/{f}: {exc}")
