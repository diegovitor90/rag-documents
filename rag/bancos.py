"""Bancos vetoriais: Chroma (local) e Pinecone (nuvem), com a mesma interface."""

import uuid
from dataclasses import dataclass
from typing import Protocol

from .documentos import Trecho


@dataclass(frozen=True)
class Resultado:
    trecho: Trecho
    similaridade: float


class BancoVetorial(Protocol):
    def substituir(self, fonte: str, trechos: list[Trecho], vetores: list[list[float]]) -> None: ...
    def buscar(self, vetor: list[float], quantidade: int) -> list[Resultado]: ...


def _metadados(trecho: Trecho) -> dict:
    return {"texto": trecho.texto, "fonte": trecho.fonte, "pagina": trecho.pagina}


def _resultado(identificador: str, dados: dict, similaridade: float) -> Resultado:
    trecho = Trecho(identificador, dados["texto"], dados["fonte"], int(dados["pagina"]))
    return Resultado(trecho, similaridade)


class BancoChroma:
    def __init__(self, colecao: str, pasta: str | None = ".chroma"):
        import chromadb

        cliente = chromadb.PersistentClient(pasta) if pasta else chromadb.EphemeralClient()
        self._colecao = cliente.get_or_create_collection(
            colecao, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )

    def substituir(self, fonte, trechos, vetores):
        antigos = set(self._colecao.get(where={"fonte": fonte}, include=[])["ids"])
        for inicio in range(0, len(trechos), 500):
            lote = trechos[inicio : inicio + 500]
            self._colecao.upsert(
                ids=[t.id for t in lote],
                embeddings=vetores[inicio : inicio + 500],
                metadatas=[_metadados(t) for t in lote],
            )
        # Só apaga a versão antiga depois de gravar a nova.
        sobras = sorted(antigos - {t.id for t in trechos})
        for inicio in range(0, len(sobras), 500):
            self._colecao.delete(ids=sobras[inicio : inicio + 500])

    def buscar(self, vetor, quantidade):
        total = self._colecao.count()
        if not total:
            return []
        achados = self._colecao.query(
            query_embeddings=[vetor],
            n_results=min(quantidade, total),
            include=["metadatas", "distances"],
        )
        return [
            _resultado(identificador, dados, 1 - distancia)
            for identificador, dados, distancia in zip(
                achados["ids"][0], achados["metadatas"][0], achados["distances"][0], strict=True
            )
        ]


class BancoPinecone:
    def __init__(self, indice: str, dimensao: int, cliente=None):
        if cliente is None:
            from pinecone import Pinecone

            cliente = Pinecone()
        if not cliente.has_index(indice):
            from pinecone import ServerlessSpec

            cliente.create_index(
                name=indice,
                dimension=dimensao,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self._indice = cliente.Index(indice)

    def substituir(self, fonte, trechos, vetores):
        versao = uuid.uuid4().hex
        for inicio in range(0, len(trechos), 100):
            lote = zip(trechos[inicio : inicio + 100], vetores[inicio : inicio + 100], strict=True)
            self._indice.upsert(
                vectors=[
                    {"id": t.id, "values": v, "metadata": {**_metadados(t), "versao": versao}}
                    for t, v in lote
                ]
            )
        # Só apaga a versão antiga depois de gravar a nova.
        self._indice.delete(filter={"fonte": {"$eq": fonte}, "versao": {"$ne": versao}})

    def buscar(self, vetor, quantidade):
        resposta = self._indice.query(vector=vetor, top_k=quantidade, include_metadata=True)
        return [_resultado(m.id, m.metadata, m.score) for m in resposta.matches]
