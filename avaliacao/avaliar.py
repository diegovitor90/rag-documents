"""Mede a busca com perguntas de gabarito: python -m avaliacao.avaliar"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

from rag.bancos import BancoChroma
from rag.embeddings import EmbeddingsLexicos, EmbeddingsOpenAI
from rag.pipeline import RAG, gerador_demonstracao

RAIZ = Path(__file__).parent


def avaliar(embeddings, tamanho_topo: int = 3) -> dict:
    banco = BancoChroma(f"avaliacao-{embeddings.nome}", pasta=None)
    rag = RAG(embeddings, banco, gerador_demonstracao, quantidade=tamanho_topo)
    for arquivo in sorted((RAIZ.parent / "exemplos").glob("*.md")):
        rag.indexar(arquivo)
    casos = json.loads((RAIZ / "perguntas.json").read_text(encoding="utf-8"))
    acertos, inverso, recusas, com_resposta, falhas = 0, 0.0, 0, 0, []
    for caso in casos:
        achados = rag.buscar(caso["pergunta"])
        if caso["fonte"] is None:
            recusas += not achados
            continue
        com_resposta += 1
        posicao = next(
            (
                n
                for n, r in enumerate(achados, start=1)
                if r.trecho.fonte == caso["fonte"] and caso["contem"] in r.trecho.texto
            ),
            None,
        )
        if posicao:
            acertos += 1
            inverso += 1 / posicao
        else:
            falhas.append(caso["pergunta"])
    return {
        "embeddings": embeddings.nome,
        f"acerto_top_{tamanho_topo}": round(acertos / com_resposta, 2),
        "mrr": round(inverso / com_resposta, 2),
        "recusas_corretas": f"{recusas}/{len(casos) - com_resposta}",
        "falhas": falhas,
    }


if __name__ == "__main__":
    load_dotenv()
    modelo = EmbeddingsOpenAI() if os.getenv("OPENAI_API_KEY") else EmbeddingsLexicos()
    print(json.dumps(avaliar(modelo), ensure_ascii=False, indent=2))
