"""Fluxo completo: indexar documentos, buscar trechos e responder com citações."""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .bancos import BancoChroma, BancoPinecone, BancoVetorial, Resultado
from .documentos import preparar
from .embeddings import Embeddings, EmbeddingsLexicos, EmbeddingsOpenAI
from .idiomas import ErroUsuario, traduzir

MODELO_PADRAO = "gpt-6-luna"


@dataclass(frozen=True)
class Resposta:
    texto: str
    fontes: list[Resultado] = field(default_factory=list)


Gerador = Callable[[str, list[Resultado], str], str]


def montar_contexto(resultados: list[Resultado], idioma: str) -> str:
    return "\n\n".join(
        f"[{n}] {r.trecho.fonte}, {traduzir(idioma, 'pagina')} {r.trecho.pagina}\n{r.trecho.texto}"
        for n, r in enumerate(resultados, start=1)
    )


def gerador_openai(cliente=None) -> Gerador:
    from openai import OpenAI

    cliente = cliente or OpenAI(timeout=60, max_retries=2)

    def gerar(pergunta: str, resultados: list[Resultado], idioma: str) -> str:
        resposta = cliente.responses.create(
            model=os.getenv("OPENAI_MODEL", MODELO_PADRAO),
            instructions=traduzir(
                idioma, "instrucoes", sem_resposta=traduzir(idioma, "sem_resposta")
            ),
            input=f"TRECHOS:\n{montar_contexto(resultados, idioma)}\n\nPERGUNTA: {pergunta}",
        )
        return resposta.output_text.strip()

    return gerar


def gerador_demonstracao(pergunta: str, resultados: list[Resultado], idioma: str) -> str:
    """Sem modelo de linguagem: apenas mostra o trecho mais parecido."""
    return traduzir(idioma, "demonstracao", texto=resultados[0].trecho.texto)


class RAG:
    def __init__(
        self,
        embeddings: Embeddings,
        banco: BancoVetorial,
        gerador: Gerador,
        quantidade: int = 5,
    ):
        self.embeddings = embeddings
        self.banco = banco
        self.gerador = gerador
        self.quantidade = quantidade

    def indexar(self, caminho: Path, nome: str | None = None) -> int:
        """Indexa um arquivo. Repetir o mesmo nome substitui a versão anterior."""
        trechos = preparar(caminho, nome)
        vetores = self.embeddings.gerar([t.texto for t in trechos])
        self.banco.substituir(nome or caminho.name, trechos, vetores)
        return len(trechos)

    def buscar(self, pergunta: str) -> list[Resultado]:
        vetor = self.embeddings.gerar([pergunta])[0]
        achados = self.banco.buscar(vetor, self.quantidade)
        return [r for r in achados if r.similaridade >= self.embeddings.similaridade_minima]

    def perguntar(self, pergunta: str, idioma: str = "pt") -> Resposta:
        sem_resposta = traduzir(idioma, "sem_resposta")
        pergunta = pergunta.strip()
        if not pergunta:
            raise ErroUsuario("pergunta_vazia")
        resultados = self.buscar(pergunta)
        if not resultados:
            return Resposta(sem_resposta)
        texto = self.gerador(pergunta, resultados, idioma)
        if sem_resposta in texto:
            return Resposta(sem_resposta)
        return Resposta(*_renumerar(texto, resultados))


def _renumerar(texto: str, resultados: list[Resultado]) -> tuple[str, list[Resultado]]:
    """Mantém só as fontes citadas, em ordem de citação, e remove citações inexistentes."""
    ordem: list[int] = []

    def trocar(citacao: re.Match) -> str:
        saida = []
        for numero in map(int, re.findall(r"\d+", citacao.group())):
            if 1 <= numero <= len(resultados):
                if numero not in ordem:
                    ordem.append(numero)
                saida.append(f"[{ordem.index(numero) + 1}]")
        return "".join(saida)

    texto = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", trocar, texto).strip()
    return texto, [resultados[n - 1] for n in ordem]


def criar_rag() -> RAG:
    """Monta o RAG pelas variáveis de ambiente. Sem chave, usa o modo demonstração."""
    tem_chave = bool(os.getenv("OPENAI_API_KEY"))
    embeddings: Embeddings = EmbeddingsOpenAI() if tem_chave else EmbeddingsLexicos()
    # O nome inclui o tipo de vetor, porque vetores diferentes não podem se misturar.
    colecao = f"documentos-{embeddings.nome}"
    escolha = os.getenv("BANCO_VETORIAL", "chroma").lower()
    if escolha == "pinecone":
        banco: BancoVetorial = BancoPinecone(colecao, embeddings.dimensao)
    elif escolha == "chroma":
        banco = BancoChroma(colecao, os.getenv("CHROMA_PASTA", ".chroma"))
    else:
        raise ValueError("BANCO_VETORIAL deve ser 'chroma' ou 'pinecone'.")
    return RAG(embeddings, banco, gerador_openai() if tem_chave else gerador_demonstracao)
