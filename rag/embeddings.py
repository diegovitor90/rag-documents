"""Geração de vetores."""

import hashlib
import math
import re
import unicodedata
from typing import Protocol


class Embeddings(Protocol):
    nome: str
    dimensao: int
    similaridade_minima: float

    def gerar(self, textos: list[str]) -> list[list[float]]: ...


class EmbeddingsOpenAI:
    nome = "text-embedding-3-small"
    dimensao = 1536
    similaridade_minima = 0.25

    def __init__(self, cliente=None):
        from openai import OpenAI

        self._cliente = cliente or OpenAI()

    def gerar(self, textos: list[str]) -> list[list[float]]:
        vetores: list[list[float]] = []
        for inicio in range(0, len(textos), 100):
            resposta = self._cliente.embeddings.create(
                model=self.nome, input=textos[inicio : inicio + 100]
            )
            vetores += [item.embedding for item in resposta.data]
        return vetores


_IGNORADAS = set(
    "a o as os um uma de da do das dos e em no na nos nas para por com sem que qual quais "
    "quanto quantos quantas como quando onde se ao aos ou ser eu meu minha the of is "
    "an are and in on for to do does it i my what when how many much which with be can".split()
)


class EmbeddingsLexicos:
    """Vetores por contagem de palavras, para rodar a demonstração sem chave.

    Compara palavras, não significado: "carro" e "automóvel" ficam distantes.
    """

    nome = "lexico"
    dimensao = 4096  # quanto maior, menos palavras diferentes caem na mesma posição
    similaridade_minima = 0.12

    def gerar(self, textos: list[str]) -> list[list[float]]:
        return [self._vetor(texto) for texto in textos]

    def _vetor(self, texto: str) -> list[float]:
        sem_acento = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
        vetor = [0.0] * self.dimensao
        for palavra in re.findall(r"[a-z0-9]+", sem_acento):
            if palavra in _IGNORADAS:
                continue
            # Os 5 primeiros caracteres aproximam plural e conjugação.
            resumo = hashlib.md5(palavra[:5].encode(), usedforsecurity=False).digest()
            vetor[int.from_bytes(resumo[:4], "big") % self.dimensao] += 1.0
        norma = math.sqrt(sum(v * v for v in vetor))
        if not norma:
            vetor[0] = 1.0
            return vetor
        return [v / norma for v in vetor]
