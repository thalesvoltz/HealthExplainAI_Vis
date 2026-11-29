"""Dicionário das 13 variáveis da base Cleveland (códigos originais da UCI)."""

FEATS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

NOME = {"age": "Idade", "sex": "Sexo", "cp": "Tipo de dor no peito", "trestbps": "Pressão em repouso", "chol": "Colesterol",
        "fbs": "Glicemia de jejum", "restecg": "ECG em repouso", "thalach": "FC máxima no esforço", "exang": "Angina no exercício",
        "oldpeak": "Depressão do ST", "slope": "Inclinação do ST", "ca": "Vasos com contraste", "thal": "Cintilografia (tálio)"}

CAT = {"sex": {0: "Feminino", 1: "Masculino"},
       "cp": {1: "Angina típica", 2: "Angina atípica", 3: "Dor não anginosa", 4: "Assintomático"},
       "fbs": {0: "Até 120 mg/dl", 1: "Acima de 120 mg/dl"},
       "restecg": {0: "Normal", 1: "Alteração ST-T", 2: "Hipertrofia VE"},
       "exang": {0: "Não", 1: "Sim"},
       "slope": {1: "Ascendente", 2: "Plana", 3: "Descendente"},
       "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
       "thal": {3: "Normal", 6: "Defeito fixo", 7: "Defeito reversível"}}

UN = {"age": " anos", "trestbps": " mmHg", "chol": " mg/dl", "thalach": " bpm", "oldpeak": " mm"}

# (mínimo, máximo, passo) dos controles deslizantes
RANGE = {"age": (29, 80, 1), "trestbps": (90, 200, 1), "chol": (120, 570, 1), "thalach": (70, 205, 1), "oldpeak": (0, 6.2, 0.1)}

REF = {"trestbps": "ref. < 120", "chol": "ref. < 200", "oldpeak": "ref. 0"}

DESC = {"age": "Idade em anos.", "sex": "Sexo registrado no estudo.",
        "cp": "Tipo de dor no peito relatada: angina típica, angina atípica, dor não anginosa ou sem dor.",
        "trestbps": "Pressão arterial sistólica em repouso, na admissão.", "chol": "Colesterol sérico total.",
        "fbs": "Glicemia de jejum acima de 120 mg/dl.", "restecg": "Resultado do eletrocardiograma em repouso.",
        "thalach": "Frequência cardíaca máxima atingida no teste de esforço.", "exang": "Angina provocada pelo exercício.",
        "oldpeak": "Depressão do segmento ST no esforço em relação ao repouso.",
        "slope": "Inclinação do segmento ST no pico do esforço.",
        "ca": "Número de vasos principais (0 a 3) vistos na fluoroscopia.", "thal": "Resultado da cintilografia com tálio."}

NUMF = [f for f in FEATS if f in RANGE]
CATF = [f for f in FEATS if f in CAT]

# Codificação que o modelo ONNX espera (card do saiyko), a partir dos códigos originais da UCI
ENC = {"cp": {1: 3, 2: 1, 3: 2, 4: 0}, "restecg": {0: 1, 1: 2, 2: 0}, "slope": {1: 2, 2: 1, 3: 0}, "thal": {3: 2, 6: 1, 7: 3}}
