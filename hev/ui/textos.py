"""Textos fixos da interface: ajuda dos ícones (i), ícones SVG, rotas, títulos e sugestões do chat."""
from hev.dominio.formatacao import FaixaRisco

# Textos de ajuda usados nos ícones informativos das páginas e dos gráficos.
INFO = {
    "risco": ("Risco Previsto", lambda: "Este valor representa a probabilidade estimada pelo modelo de haver estreitamento superior a 50% em uma artéria coronária, confirmado pelo critério usado na angiografia do estudo original. " + f"Faixas atuais: {FaixaRisco.descricao()} " + "O resultado é uma estimativa populacional. Não é um diagnóstico isolado. Considere exames, sinais, contexto clínico e julgamento profissional."),
    "base": ("Valor Base do Modelo", "É a previsão inicial antes de considerar as características específicas deste paciente. Mostra o comportamento médio da base utilizada. A explicação SHAP soma os efeitos individuais das variáveis a partir desse ponto: contribuições vermelhas aumentam o risco e contribuições azuis diminuem o risco."),
    "shap": ("Valores SHAP", "SHAP responde à pergunta: quanto cada característica mudou a previsão deste paciente em relação à previsão média da base? Barras à direita ou vermelhas empurram o risco para cima. Barras à esquerda ou azuis empurram para baixo. Quanto maior o comprimento da barra, maior o impacto daquela variável na previsão apresentada."),
    "lime": ("Regras LIME", "LIME cria uma explicação local com regras simples para o paciente atual. Por exemplo, uma variável pode indicar que depressão elevada do segmento ST aumenta a previsão. As barras verdes mostram fatores que favorecem a doença e as vermelhas, fatores que a reduzem. LIME explica o comportamento aproximado ao redor deste paciente. Não descreve a causa clínica nem o efeito de tratar uma variável."),
    "arvore": ("Árvore de Decisão", "Uma das árvores que compõem o Random Forest. Cada nó divide os pacientes por uma variável; a cor indica a classe predominante. O modelo final combina centenas de árvores como esta."),
    "whatif": ("Simulação de Cenários (what-if)", "Altere o valor das variáveis para testar o impacto de mudanças no diagnóstico previsto. É uma simulação hipotética do modelo, não o efeito de um tratamento."),
    "roc": ("Curva ROC", "A curva mostra como o modelo equilibra sensibilidade e falsos positivos em diferentes pontos de corte. Sensibilidade é a capacidade de encontrar pacientes com doença. Falso positivo é classificar como doente quem não tem. Quanto mais próxima a curva do canto superior esquerdo, melhor. AUC 0,5 indica desempenho semelhante ao acaso e 1,0 separação perfeita."),
    "calib": ("Calibração", "Os pacientes são divididos em grupos pelo risco previsto e a proporção real de doença é comparada a esse risco. Quando os pontos ficam próximos da linha diagonal, um risco previsto de 40%, por exemplo, corresponde aproximadamente a doença em 40% dos pacientes desse grupo."),
    "matriz": ("Matriz de Confusão", "A matriz resume acertos e erros ao usar o corte de 50%. VP são doentes corretamente identificados. FN são doentes não identificados. FP são alarmes em pacientes sem doença. VN são ausências corretamente identificadas."),
    "metricas": ("Métricas", "Valores informados pelo autor do modelo no teste dele e valores medidos aqui. A base inclui pacientes usados no treino do autor, por isso pode parecer melhor do que seria em pacientes novos."),
    "faixas": ("Faixas de Risco", FaixaRisco.descricao),  # função: o texto segue os limites atuais
    "desfecho": ("Desfecho por Faixa", "Para cada faixa de risco do modelo, quantos pacientes tinham de fato doença na angiografia. Se as faixas fazem sentido, a vermelha deve ter muito mais doentes que a verde."),
    "dist": ("Distribuição do Risco Previsto", "Quantos pacientes caem em cada faixa de 10 pontos percentuais de risco."),
    "fatores": ("Fatores que Mais Pesam na População", "Média do peso absoluto (SHAP) de cada variável nas previsões de todos os pacientes."),
    "shap_media": ("O Que é o SHAP", "SHAP é um método que mostra quanto cada informação do paciente pesou no risco calculado pelo modelo. "
                   "Para cada paciente, ele mede quanto cada variável empurrou o risco para cima ou para baixo. Neste gráfico, juntamos todos os pacientes: "
                   "o número é quanto aquela variável muda o risco, em média, em pontos percentuais (0,12 = 12 pontos). Quanto maior a barra, mais o modelo "
                   "se apoia nessa informação para decidir. O gráfico não diz se a variável aumenta ou diminui o risco, só o quanto ela pesa."),
    "gradcam": ("Grad-CAM", "Cores quentes marcam as áreas da imagem que mais empurraram a decisão para tuberculose. Não é o contorno da lesão: é onde o modelo prestou atenção."),
    "probs": ("Probabilidades", "Saída do modelo pronto JRLR22/rt26 (DenseNet121) para as duas classes. O corte usado é 50%."),
    "fonte": ("Fonte da Imagem", "Rahman é da mesma origem das imagens de treino do modelo. Montgomery vem de outro hospital: mostra se o modelo funciona fora da base em que foi treinado."),
    "summary": ("Resumo Geral SHAP", "Este gráfico resume o modelo para todos os pacientes. Cada ponto representa um paciente e cada linha representa uma variável. Pontos à direita mostram que a variável aumentou a previsão. Pontos à esquerda mostram que ela reduziu a previsão. Vermelho indica valor alto da variável e azul indica valor baixo."),
    "force": ("Force Plot (SHAP)", "Explica a previsão deste paciente: parte do valor base (média do modelo) e mostra as variáveis que empurram para cima (vermelho) e para baixo (azul) até chegar ao valor previsto, f(x)."),
    "dep": ("Dependence Plot (SHAP)", "Mostra como o efeito de uma variável muda conforme o valor dela, para todos os pacientes. A cor indica a variável que mais interage com ela."),
    "strip": ("Probabilidade por Fonte e Rótulo", "Cada ponto é uma radiografia. Na fonte Rahman o modelo separa bem os grupos. Na Montgomery, quase tudo fica abaixo do corte. Clique num ponto para abrir a imagem."),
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
    "tb": ("Exames de Imagem", "Grad-CAM em Radiografia de Tórax", "Radiografias"),
    "meta_cardio": ("Dados Clínicos", "Metadados", None),
    "meta_imagem": ("Exames de Imagem", "Metadados", None),
    "calib_cardio": ("Dados Clínicos", "Calibragem do Modelo", None),
}

# Sugestões de pergunta do chat, por tela.
CHIPS = {
    "cardio": lambda c: [f"Por que o risco do paciente {c.get('pid')} está nesse nível?", "O que os pacientes semelhantes indicam?",
                         "Quais as limitações desta predição?", "Explique como para um paciente"],
    "gestao": lambda c: ["Quais fatores mais pesam na população?", "O modelo é confiável para priorizar pacientes?", "Resuma a situação em 3 linhas"],
    "tb": lambda c: ["O que o mapa Grad-CAM mostra nesta radiografia?", "Devo confiar nesta explicação?", "Compare a previsão com o laudo"],
    "tbg": lambda c: ["O modelo acerta nas imagens da fonte Montgomery?", "Por que o desempenho muda entre as fontes?"],
    "meta_cardio": lambda c: ["De onde vêm os dados de cardiologia?", "Quais modelos clínicos são usados e quem os publicou?"],
    "meta_imagem": lambda c: ["De onde vêm as radiografias?", "Qual modelo analisa as imagens e como foi explicado?"],
}

# Abre um site de evidência médica numa janela pop-up ao lado (callback no navegador).
POPUP = """function(n){
    if(!n){return window.dash_clientside.no_update;}
    var w = 600, h = Math.min(screen.availHeight - 40, 920), left = Math.max(0, screen.availWidth - w - 20);
    var win = window.open('%s', '%s', 'popup=yes,width=' + w + ',height=' + h + ',left=' + left + ',top=20');
    if(win){ win.focus(); return ''; }
    return 'O navegador bloqueou a janela: libere pop-ups para este site.';
}"""
