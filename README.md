---
title: HealthExplainAI Vis
sdk: docker
app_port: 7860
---

# HealthExplainAI Vis

Framework interativo de IA explicável (XAI) para profissionais de saúde, feito em Python com [Dash](https://dash.plotly.com/).
Nos dados clínicos, a classificação da doença coronariana tem três modelos à escolha: regressão logística
pronta do Hugging Face (ONNX), Random Forest e XGBoost. As explicações usam as bibliotecas SHAP e LIME.
Nos exames de imagem o modelo é pronto, do Hugging Face.

| Módulo | Dados | Modelo pronto | Explicação |
|---|---|---|---|
| Dados clínicos (cardiologia) | [xaitalk/heart-disease-cleveland](https://huggingface.co/datasets/xaitalk/heart-disease-cleveland) (UCI, 297 pacientes) | [saiyko/heart-disease-onnx](https://huggingface.co/saiyko/heart-disease-onnx) + modelos treinados aqui (scikit-learn, XGBoost) | SHAP (force, bar e waterfall plot do paciente; summary plot na gestão) e LIME |
| Exames de imagem (tuberculose) | [Rahman](https://huggingface.co/datasets/realsudarshan/chest-xray-tb-pneumonia) e [Montgomery](https://huggingface.co/datasets/Famatsu123/Montgomery), 60 radiografias | [JRLR22/rt26-models](https://huggingface.co/JRLR22/rt26-models) (DenseNet121) | Grad-CAM |

## Rodar no computador

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Abra http://127.0.0.1:8050 (no Windows, `localhost` é mais lento porque tenta IPv6 primeiro; `0.0.0.0` não abre no navegador).

O servidor sobe em poucos segundos. Na primeira vez, ele treina o Random Forest e o XGBoost em segundo plano e
salva os modelos em `data/model_cache/` e o SHAP da base em `data/shap_cache/`; nas próximas, carrega tudo do disco
em menos de 1 s. Se a tela pedir algo que ainda está sendo calculado, ela espera esse cálculo em vez de repetir o trabalho.

Para incluir um modelo novo: crie uma subclasse de `ModeloClassificacao` num arquivo em `hev/modelos/`
e adicione-a em `RegistroModelos.CLASSES`. A tela, as métricas e as explicações passam a oferecê-lo.

Variáveis opcionais: `PORT` (padrão 8050), `HOST` (padrão 127.0.0.1; use 0.0.0.0 para acesso pela rede),
`DEBUG=0` (desliga o recarregamento automático, que vem ligado: ao salvar um .py o servidor reinicia e a página se atualiza sozinha), `AQUECER=0` (não pré-calcula os modelos).

## Agente conversacional

- **Claude**: responde só com os dados da ferramenta, consultando funções Python (`hev/assistente/agente.py`).
  Precisa de uma chave da API da Anthropic (uso pago por token):
  ```bash
  # Windows (PowerShell):  $env:ANTHROPIC_API_KEY="sk-ant-..."
  # Linux/Mac:             export ANTHROPIC_API_KEY="sk-ant-..."
  ```
  Opcional: `ANTHROPIC_MODEL` (padrão `claude-sonnet-5-5`).
- **OpenEvidence e UpToDate**: não têm API aberta. No menu, em "Evidência médica", cada um abre o site numa janela pop-up ao lado da ferramenta.

Nunca coloque chaves no código nem no GitHub: use variáveis de ambiente (no Hugging Face Spaces, em *Settings > Variables and secrets*).

## Publicar no Hugging Face Spaces

1. Crie um Space novo do tipo **Docker**.
2. Envie todos os arquivos desta pasta (o `Dockerfile` já está pronto e o cabeçalho deste README configura o Space).
3. Em *Settings > Variables and secrets*, crie o secret `ANTHROPIC_API_KEY`.

## Estrutura

`main.py` é o único ponto de entrada. Ele cria `HealthExplainApp` (`hev/aplicacao.py`), que monta os serviços,
o layout e registra os grupos de callbacks. Cada camada fica num arquivo próprio e só conversa com a de baixo:
páginas e callbacks usam os serviços; os serviços usam o repositório de dados e os modelos.

```
main.py                         ponto de entrada (python main.py | gunicorn main:server)
hev/
  config.py                     Configuracao: caminhos, host, porta, debug
  aplicacao.py                  HealthExplainApp: cria o Dash, registra callbacks, inicia o servidor
  servicos.py                   Servicos: cria e guarda todos os serviços; aquecimento em segundo plano
  dominio/variaveis.py          dicionário das 13 variáveis da base Cleveland
  dominio/formatacao.py         Formatador (números pt-BR) e FaixaRisco (semáforo)
  util/cache.py                 CacheCalculo: cache com trava, calcula cada chave uma vez só
  dados/repositorio.py          RepositorioDados: leitura dos JSON de data/
  modelos/onnx_cardio.py        ModeloOnnxCardio: execução do arquivo ONNX do Hugging Face
  modelos/base.py               ModeloClassificacao: interface comum (treinar, prever, explicador SHAP)
  modelos/logistico.py          ModeloLogistico: regressão logística pronta (ONNX)
  modelos/arvores.py            ModeloArvores: base dos modelos de árvores (TreeExplainer)
  modelos/random_forest.py      ModeloRandomForest
  modelos/xgboost_modelo.py     ModeloXGBoost
  modelos/registro.py           RegistroModelos: cria cada modelo sob demanda, salva/carrega de data/model_cache/, métricas
  xai/render.py                 RenderizadorPng: matplotlib para PNG, com trava entre threads
  xai/shap_servico.py           ServicoShap: force, bar, waterfall e summary plot (gráficos nativos do SHAP, em PNG) e árvore
  xai/lime_servico.py           ServicoLime: gráfico (Plotly) e texto numa única execução
  assistente/agente.py          AssistenteClaude e FerramentasAgente (Claude com ferramentas)
  ui/textos.py                  textos de ajuda, ícones, rotas e sugestões do chat
  ui/componentes.py             Componentes: cartões, etiquetas, ícones de ajuda, tabelas
  ui/figuras.py                 FabricaFiguras: gráficos Plotly
  ui/layout.py                  LayoutPrincipal: menu, cabeçalho e janela do chat
  ui/paginas/                   uma classe por página (Pagina é a base)
  callbacks/                    um GrupoCallbacks por área: navegação, cardio, explicação, gestão, imagem, metadados, chat
assets/             estilo (tema claro) e Bootstrap
data/               dados pré-processados em JSON (pacientes, LIME, radiografias com Grad-CAM, métricas)
models/             saiyko_model.onnx (modelo pronto, 1 KB)
preparo/            scripts que geraram os JSON a partir dos dados e modelos do Hugging Face
```

As regras LIME e os mapas Grad-CAM foram calculados uma vez pelos scripts em `preparo/` (só inferência).
O risco, o SHAP e a simulação de cardiologia são calculados ao vivo pelo arquivo ONNX.
