---
title: HealthExplainAI Vis
sdk: docker
app_port: 7860
---

# HealthExplainAI Vis

Framework interativo de IA explicável (XAI) para profissionais de saúde, feito em Python com [Dash](https://dash.plotly.com/).
Nos dados clínicos, a classificação da doença coronariana tem três modelos à escolha: regressão logística
pronta do Hugging Face (ONNX), Random Forest e XGBoost. As explicações usam as bibliotecas SHAP e LIME.
Nos exames de imagem, uma DenseNet121 pronta (Doerrich, Hugging Face) classifica ultrassonografias de mama do BreastMNIST. As explicações Grad-CAM, SHAP e LIME são calculadas uma vez pelo script offline `preparo/mama_breastmnist.py`, e o app só lê os resultados.

| Módulo | Dados | Modelo pronto | Explicação |
|---|---|---|---|
| Dados clínicos (cardiologia) | [xaitalk/heart-disease-cleveland](https://huggingface.co/datasets/xaitalk/heart-disease-cleveland) (UCI, 297 pacientes) | [saiyko/heart-disease-onnx](https://huggingface.co/saiyko/heart-disease-onnx) + modelos treinados aqui (scikit-learn, XGBoost) | SHAP (force, bar e waterfall plot do paciente; summary plot na gestão) e LIME |
| Exames de imagem (câncer de mama) | [BreastMNIST](https://medmnist.com/) (MedMNIST v2), ultrassonografias, divisão oficial 546 / 78 / 156, painel mostra as 156 de teste | [sdoerrich97/colorist_densenet121_breastmnist](https://huggingface.co/sdoerrich97/colorist_densenet121_breastmnist_s71397589) (DenseNet121) | Grad-CAM (pytorch-grad-cam), SHAP (image_plot) e LIME (superpixels), com as figuras das próprias bibliotecas |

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

- **Assistente IA (gratuito)**: RAG por ferramentas. A cada pergunta, o modelo de linguagem consulta funções Python
  (`hev/assistente/agente.py`) que leem os pacientes, os modelos, o SHAP, o LIME e as métricas, e responde só com isso.
  Padrão: **Google Gemini** no plano gratuito. Crie a chave em https://aistudio.google.com/apikey e grave-a num
  arquivo `.env` na raiz do projeto (ele não vai para o GitHub):
  ```
  GEMINI_API_KEY=sua-chave
  ```
  Outros provedores gratuitos, pela variável `LLM_PROVEDOR`: `groq` (chave `GROQ_API_KEY`, em https://console.groq.com)
  ou `ollama` (roda no próprio computador, sem chave; precisa do Ollama instalado e de `ollama pull qwen2.5:7b`).
  Opcional: `LLM_MODELO` troca o modelo padrão do provedor (Gemini: `gemini-2.5-flash`).
- **OpenEvidence e UpToDate**: não têm API aberta. No menu, em "Evidência médica", cada um abre o site numa janela pop-up ao lado da ferramenta.

Nunca coloque chaves no código nem no GitHub: use variáveis de ambiente (no Hugging Face Spaces, em *Settings > Variables and secrets*).

## Publicar no Hugging Face Spaces

1. Crie um Space novo do tipo **Docker**.
2. Envie todos os arquivos desta pasta (o `Dockerfile` já está pronto e o cabeçalho deste README configura o Space).
3. Em *Settings > Variables and secrets*, crie o secret `GEMINI_API_KEY`.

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
  assistente/agente.py          AssistenteIA e FerramentasAgente (Gemini, Groq ou Ollama com ferramentas)
  ui/textos.py                  textos de ajuda, ícones, rotas e sugestões do chat
  ui/componentes.py             Componentes: cartões, etiquetas, ícones de ajuda, tabelas
  ui/figuras.py                 FabricaFiguras: gráficos Plotly
  ui/layout.py                  LayoutPrincipal: menu, cabeçalho e janela do chat
  ui/paginas/                   uma classe por página (Pagina é a base)
  callbacks/                    um GrupoCallbacks por área: navegação, cardio, explicação, gestão, imagem, metadados, chat
assets/             estilo (tema claro) e Bootstrap
data/               dados pré-processados em JSON (pacientes, LIME, imagens com Grad-CAM, SHAP e LIME, métricas)
models/             saiyko_model.onnx (modelo pronto, 1 KB)
preparo/            scripts que geraram os JSON a partir dos dados e modelos do Hugging Face
```

As regras LIME e os mapas de imagem foram calculados uma vez pelos scripts em `preparo/` (só inferência). O script de mama leva cerca de 2 h em CPU e precisa de `pip install -r preparo/requirements-preparo.txt`.
O risco, o SHAP e a simulação de cardiologia são calculados ao vivo pelo arquivo ONNX.
