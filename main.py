"""HealthExplainAI Vis: ponto de entrada único.

Local:     python main.py            e abra http://127.0.0.1:8050
Produção:  gunicorn main:server
Variáveis: HOST, PORT, DEBUG=0 (desliga o recarregamento automático), AQUECER=0 (não pré-calcula os modelos), GEMINI_API_KEY (assistente IA, gratuito; também lida do arquivo .env).
"""
from hev.aplicacao import HealthExplainApp

aplicacao = HealthExplainApp()
server = aplicacao.server  # usado pelo gunicorn


def main():
    aplicacao.iniciar()


if __name__ == "__main__":
    main()
