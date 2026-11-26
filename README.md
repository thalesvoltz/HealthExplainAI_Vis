---
title: HealthExplainAI Vis
sdk: docker
app_port: 7860
---

# HealthExplainAI Vis

Framework interativo de IA explicável (XAI) para profissionais de saúde, feito em Python com [Dash](https://dash.plotly.com/).
Nos dados clínicos há três tarefas, cada uma com mais de um modelo à escolha (menu suspenso):
classificação (regressão logística pronta do Hugging Face, Random Forest, XGBoost, rede neural MLP),
regressão da FC máxima no esforço (linear, Random Forest, XGBoost) e agrupamento não supervisionado
(K-means, hierárquico, mistura gaussiana). As explicações usam as bibliotecas SHAP e LIME.
Nos exames de imagem o modelo é pronto, do Hugging Face.

| Módulo | Dados | Modelo pronto | Explicação |
|---|---|---|---|
| Dados clínicos (cardiologia) | [xaitalk/heart-disease-cleveland](https://huggingface.co/datasets/xaitalk/heart-disease-cleveland) (UCI, 297 pacientes) | [saiyko/heart-disease-onnx](https://huggingface.co/saiyko/heart-disease-onnx) + modelos treinados aqui (scikit-learn, XGBoost) | SHAP (summary, force, dependence) e LIME |
| Exames de imagem (tuberculose) | [Rahman](https://huggingface.co/datasets/realsudarshan/chest-xray-tb-pneumonia) e [Montgomery](https://huggingface.co/datasets/Famatsu123/Montgomery), 60 radiografias | [JRLR22/rt26-models](https://huggingface.co/JRLR22/rt26-models) (DenseNet121) | Grad-CAM |

## Rodar no computador

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Abra http://localhost:8050

## Agente conversacional

- **Claude**: responde só com os dados da ferramenta, consultando funções Python (`hev/assistente.py`).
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

`app.py` é o ponto de entrada e contém o layout das páginas e os callbacks do Dash, agrupados por área. A classe `DashboardApplication` configura e inicia o servidor. `DashboardComponents` concentra a criação de elementos visuais reutilizados, como cartões, etiquetas e ícones informativos. As funções de análise permanecem nos módulos especializados em `hev/`.

```
app.py              layout, páginas e callbacks
hev/dados.py        dados e execução do modelo ONNX
hev/modelos.py      modelos de classificação, regressão e agrupamento (treino e validação cruzada)
hev/xai.py          gráficos SHAP e LIME
hev/figuras.py      gráficos Plotly
hev/assistente.py   agente conversacional (Claude com ferramentas) e pergunta da OpenEvidence
assets/             estilo (tema claro) e Bootstrap
data/               dados pré-processados em JSON (pacientes, LIME, radiografias com Grad-CAM, métricas)
models/             saiyko_model.onnx (modelo pronto, 1 KB)
preparo/            scripts que geraram os JSON a partir dos dados e modelos do Hugging Face
```

As regras LIME e os mapas Grad-CAM foram calculados uma vez pelos scripts em `preparo/` (só inferência).
O risco, o SHAP e a simulação de cardiologia são calculados ao vivo pelo arquivo ONNX.
