"""Textos fixos da interface: ajuda dos ícones (i), ícones SVG, rotas, títulos e sugestões do chat."""
from hev.dominio.formatacao import FaixaRisco

# Textos de ajuda usados nos ícones informativos das páginas e dos gráficos.
INFO = {
    "risco": ("Risco Previsto", lambda: "Este valor representa a probabilidade estimada pelo modelo de haver estreitamento superior a 50% em uma artéria coronária, confirmado pelo critério usado na angiografia do estudo original. " + f"Faixas atuais: {FaixaRisco.descricao()} " + "O resultado é uma estimativa populacional. Não é um diagnóstico isolado. Considere exames, sinais, contexto clínico e julgamento profissional."),
    "base": ("Valor Base do Modelo", "É a previsão inicial antes de considerar as características específicas deste paciente. Mostra o comportamento médio da base utilizada. A explicação SHAP soma os efeitos individuais das variáveis a partir desse ponto: contribuições vermelhas aumentam o risco e contribuições azuis diminuem o risco."),
    "shap": ("Valores SHAP", "SHAP responde à pergunta: quanto cada característica mudou a previsão deste paciente em relação à previsão média da base? Barras à direita ou vermelhas empurram o risco para cima. Barras à esquerda ou azuis empurram para baixo. Quanto maior o comprimento da barra, maior o impacto daquela variável na previsão apresentada."),
    "lime": ("Regras LIME", "LIME cria uma explicação local com regras simples para o paciente atual. Por exemplo, uma variável pode indicar que depressão elevada do segmento ST aumenta a previsão. As barras verdes mostram fatores que favorecem a doença e as vermelhas, fatores que a reduzem. LIME explica o comportamento aproximado ao redor deste paciente. Não descreve a causa clínica nem o efeito de tratar uma variável."),
    "lime_html": ("Explanation Plot (LIME)", "A visualização completa da biblioteca LIME para o paciente atual: as probabilidades previstas, as regras locais com o peso de cada uma e o valor do paciente em cada variável. Como no bar plot, as regras são uma aproximação do modelo ao redor deste paciente, não a causa clínica."),
    "arvore": ("Árvore de Decisão", "Uma das árvores que compõem o Random Forest. Cada nó divide os pacientes por uma variável, e a cor indica a classe predominante. O modelo final combina centenas de árvores como esta."),
    "whatif": ("Simulação de Cenários (what-if)", "Altere o valor das variáveis para testar o impacto de mudanças no diagnóstico previsto. É uma simulação hipotética do modelo, não o efeito de um tratamento."),
    "roc": ("Curva ROC", "A curva mostra como o modelo equilibra o Recall (sensibilidade) e os falsos positivos em diferentes pontos de corte. Recall é a capacidade de encontrar pacientes com doença. Falso positivo é classificar como doente quem não tem. Quanto mais próxima a curva do canto superior esquerdo, melhor. AUC 0,5 indica desempenho semelhante ao acaso e 1,0 separação perfeita."),
    "calib": ("Calibração", "Os pacientes são divididos em grupos pelo risco previsto e a proporção real de doença é comparada a esse risco. Quando os pontos ficam próximos da linha diagonal, um risco previsto de 40%, por exemplo, corresponde aproximadamente a doença em 40% dos pacientes desse grupo."),
    "matriz": ("Matriz de Confusão", "A matriz resume acertos e erros ao usar o corte de 50%. VP são doentes corretamente identificados. FN são doentes não identificados. FP são alarmes em pacientes sem doença. VN são ausências corretamente identificadas."),
    "roc_rx": ("Curva ROC", "A curva mostra como o modelo equilibra o Recall (sensibilidade) e os falsos positivos em diferentes pontos de corte. Recall é a capacidade de encontrar lesões malignas. Falso positivo é classificar como maligna uma lesão benigna ou normal. Quanto mais próxima a curva do canto superior esquerdo, melhor. AUC 0,5 indica desempenho semelhante ao acaso e 1,0 separação perfeita."),
    "matriz_rx": ("Matriz de Confusão", "A matriz resume acertos e erros ao usar o corte de 50%. VP são lesões malignas corretamente identificadas. FN são lesões malignas não identificadas. FP são alarmes em imagens benignas ou normais. VN são imagens benignas ou normais corretamente identificadas."),
    "metricas": ("Métricas de Performance", "Indicam o quanto o modelo acerta ao classificar os casos. Cada métrica olha o desempenho por um ângulo diferente: acertos no geral, alarmes corretos, casos encontrados e capacidade de separar as classes."),
    "m_auc": ("AUC-ROC (Área sob a Curva ROC)", "Mede o quanto o modelo consegue separar quem tem doença de quem não tem. 50% equivale a tirar no cara ou coroa e 100% é a separação perfeita. Não depende do ponto de corte."),
    "m_acc": ("Acurácia (Accuracy)", "De cada 100 pacientes, quantos o modelo classificou certo (com ou sem doença), usando o corte de 50%. (VP + VN) / total."),
    "m_prec": ("Precisão (Precision)", "De cada 100 pacientes que o modelo apontou como doentes, quantos têm a doença de fato. Quanto maior, menos alarmes falsos. VP / (VP + FP)."),
    "m_f1": ("F1 Score", "Média harmônica entre Precisão e Recall. Só fica alto quando o modelo encontra os doentes e, ao mesmo tempo, erra pouco ao apontá-los."),
    "m_sens": ("Recall (Sensibilidade)", "De cada 100 pacientes que têm a doença, quantos o modelo encontrou. Quanto maior, menos doentes passam despercebidos. VP / (VP + FN)."),
    "metricas_rx": ("Métricas de Performance", "Indicam o quanto o modelo acerta ao classificar os casos. Cada métrica olha o desempenho por um ângulo diferente: acertos no geral, alarmes corretos, casos encontrados e capacidade de separar as classes."),
    "faixas": ("Faixas de Risco", FaixaRisco.descricao),  # função: o texto segue os limites atuais
    "desfecho": ("Desfecho por Faixa", "Para cada faixa de risco do modelo, quantos pacientes tinham de fato doença na angiografia. Se as faixas fazem sentido, a vermelha deve ter muito mais doentes que a verde."),
    "fatores": ("Fatores que Mais Pesam na População", "Explicação global do modelo, com todos os pacientes da base. As variáveis estão em ordem de peso: "
                "no topo, as que mais mudam o risco previsto, em média."),
    "gradcam": ("Grad-CAM", "Usa a atenção interna da rede para gerar um mapa de calor. Cores quentes marcam as áreas que mais pesaram para a classe prevista (maligno ou benigno). Não é o contorno da lesão, é onde o modelo prestou atenção para tomar a decisão."),
    "shap_rx": ("SHAP (Partition Explainer)", "Desfoca partes da imagem, de blocos grandes a pequenos, e mede quanto a probabilidade de maligno muda. Vermelho empurra para maligno e azul, para benigno."),
    "lime_rx": ("LIME com Superpixels", "Divide a imagem em regiões de pixels parecidos (superpixels), apaga combinações delas, observa as previsões e ajusta um modelo simples ao redor desta imagem. Mostra as 5 regiões de maior peso: verde apoia a decisão do modelo e vermelho a contraria."),
    "probs": ("Probabilidades", "Saída da DenseNet121 pronta (Doerrich) para as duas classes. O corte usado é 50%."),
    "fonte": ("Conjunto de Teste", "O BreastMNIST já vem dividido em treino, validação e teste. Todas as imagens mostradas aqui são do teste: o modelo não as viu no treino."),
    "force": ("Force Plot (SHAP)", "Explica a previsão deste paciente: parte do valor base (média do modelo) e mostra as variáveis que empurram para cima (vermelho) e para baixo (azul) até chegar ao valor previsto, f(x)."),
    "bar": ("Bar Plot (SHAP)", "Explica a previsão deste paciente: cada barra é uma variável, com o quanto ela aumentou (vermelho) ou reduziu (azul) a probabilidade prevista em relação ao valor base (+0,10 = 10 pontos percentuais). As variáveis de menor efeito aparecem somadas na última linha."),
    "waterfall": ("Waterfall Plot (SHAP)", "Explica a previsão deste paciente passo a passo: começa no valor base, E[f(X)] (média do modelo), embaixo, e soma o efeito de uma variável por linha até chegar ao valor previsto, f(x), no topo. Vermelho soma risco e azul subtrai."),
    "desfecho_rx": ("Desfecho por Faixa", "Para cada faixa de risco do modelo, quantas imagens eram de fato de lesão maligna no rótulo da base. Se as faixas fazem sentido, a vermelha deve ter muito mais lesões malignas que a verde."),
}

# Caminhos SVG dos ícones do menu lateral.
ICON = {
    "cardio": "M4 19V5M4 19h16M8 15l3-4 3 2 5-6",
    "tb": "M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M9 12a3 3 0 1 0 6 0a3 3 0 1 0-6 0",
    "meta": "M5 6c0-1.7 3.1-3 7-3s7 1.3 7 3-3.1 3-7 3-7-1.3-7-3zM5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3",
    "chat": "M4 5h16v11H9l-5 4zM8 10h8M8 13h5",
    "ext": "M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5",
    "calib": "M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0M14 4v4M8 10v4M16 16v4",
    "zoom": "M10.5 17.5a7 7 0 1 0 0-14a7 7 0 0 0 0 14zM20.5 20.5l-5-5M10.5 7.5v6M7.5 10.5h6",
}

LOGO = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' "
        "stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M3 12h4l2-5 4 10 2-5h6'/></svg>")

# Rotas e títulos apresentados no cabeçalho de cada página.
ROTAS = {
    "/": "cardio",
    "/imagem": "tb",
    "/metadados": "meta_cardio",
    "/metadados/cardio": "meta_cardio",
    "/metadados/imagem": "meta_imagem",
    "/calibragem/cardio": "calib_cardio",
}
TITULOS = {
    "cardio": ("Dados Clínicos", "Doença Coronariana", "Doença Coronariana"),
    "tb": ("Exames de Imagem", "Ultrassonografia de Mama", "Ultrassonografia de Mama"),
    "meta_cardio": ("Dados Clínicos", "Metadados", None),
    "meta_imagem": ("Exames de Imagem", "Metadados", None),
    "calib_cardio": ("Dados Clínicos", "Calibragem do Modelo", None),
}

# Sugestões de pergunta do chat, por tela.
CHIPS = {
    "cardio": lambda c: [f"Por que o risco do paciente {c.get('pid')} está nesse nível?", "O que os pacientes semelhantes indicam?",
                         "Quais as limitações desta predição?", "Explique como para um paciente"],
    "gestao": lambda c: ["Quais fatores mais pesam na população?", "O modelo é confiável para priorizar pacientes?", "Resuma a situação em 3 linhas"],
    "tb": lambda c: ["Os três métodos concordam nesta imagem?", "O que o mapa SHAP mostra aqui?", "Devo confiar nesta explicação?"],
    "tbg": lambda c: ["Quantas lesões malignas o modelo deixa passar?", "De onde vem o modelo de imagem e como foi avaliado?"],
    "meta_cardio": lambda c: ["De onde vêm os dados de cardiologia?", "Quais modelos clínicos são usados e quem os publicou?"],
    "meta_imagem": lambda c: ["De onde vêm as imagens de mama?", "Qual modelo analisa as imagens e como foi explicado?"],
}

# Abre um site de evidência médica numa janela pop-up ao lado (callback no navegador).
POPUP = """function(n){
    if(!n){return window.dash_clientside.no_update;}
    var w = 600, h = Math.min(screen.availHeight - 40, 920), left = Math.max(0, screen.availWidth - w - 20);
    var win = window.open('%s', '%s', 'popup=yes,width=' + w + ',height=' + h + ',left=' + left + ',top=20');
    if(win){ win.focus(); return ''; }
    return 'O navegador bloqueou a janela: libere pop-ups para este site.';
}"""
