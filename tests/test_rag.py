"""Testes sem rede: vetores léxicos, Chroma em memória e um Pinecone simulado."""

import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from avaliacao.avaliar import avaliar
from rag.bancos import BancoChroma, BancoPinecone
from rag.documentos import dividir_texto, preparar
from rag.embeddings import EmbeddingsLexicos
from rag.idiomas import TEXTOS, ErroUsuario
from rag.pipeline import RAG, gerador_demonstracao, gerador_openai

SEM_RESPOSTA = TEXTOS["pt"]["sem_resposta"]


class IndiceFalso:
    """Imita as operações do Pinecone usadas no projeto."""

    def __init__(self):
        self.itens = {}

    def upsert(self, *, vectors):
        self.itens |= {v["id"]: v for v in vectors}

    def delete(self, *, filter):
        def casa(dados):
            return all(
                dados[campo] == regra["$eq"] if "$eq" in regra else dados[campo] != regra["$ne"]
                for campo, regra in filter.items()
            )

        self.itens = {k: v for k, v in self.itens.items() if not casa(v["metadata"])}

    def query(self, *, vector, top_k, include_metadata):
        pontos = [
            SimpleNamespace(
                id=k,
                metadata=v["metadata"],
                score=sum(a * b for a, b in zip(vector, v["values"], strict=True)),
            )
            for k, v in self.itens.items()
        ]
        pontos.sort(key=lambda p: -p.score)
        return SimpleNamespace(matches=pontos[:top_k])


@pytest.fixture(params=["chroma", "pinecone"])
def banco(request):
    if request.param == "chroma":
        return BancoChroma(f"t-{uuid.uuid4().hex}", pasta=None)
    indice = IndiceFalso()
    cliente = SimpleNamespace(has_index=lambda nome: True, Index=lambda nome: indice)
    return BancoPinecone("t", 4096, cliente)


def criar(banco, saida="ok [1]"):
    return RAG(EmbeddingsLexicos(), banco, lambda pergunta, resultados, idioma: saida)


def escrever(pasta, nome, texto):
    caminho = pasta / nome
    caminho.write_text(texto, encoding="utf-8")
    return caminho


def test_divisao_respeita_tamanho_e_nao_perde_texto():
    texto = " ".join(f"palavra{n}." for n in range(500))
    trechos = dividir_texto(texto, 300, 50)
    assert all(len(t) <= 300 for t in trechos)
    assert {p for t in trechos for p in t.split()} == set(texto.split())


def test_divisao_termina_em_texto_sem_espacos():
    assert "".join(dividir_texto("x" * 1000, 300, 0)) == "x" * 1000
    assert dividir_texto("   ") == []


def test_formato_nao_suportado_e_arquivo_vazio(tmp_path):
    with pytest.raises(ValueError, match="não suportado"):
        preparar(escrever(tmp_path, "a.exe", "x"))
    with pytest.raises(ValueError, match="Nenhum texto"):
        preparar(escrever(tmp_path, "a.txt", " "))


def test_encontra_o_documento_certo(tmp_path, banco):
    rag = criar(banco)
    rag.indexar(escrever(tmp_path, "gato.txt", "O gato dorme no telhado."))
    rag.indexar(escrever(tmp_path, "nota.txt", "A nota fiscal vence na terça."))
    resposta = rag.perguntar("Quando vence a nota fiscal?")
    assert resposta.fontes[0].trecho.fonte == "nota.txt"


def test_reindexar_substitui_so_a_versao_antiga(tmp_path, banco):
    rag = criar(banco)
    rag.indexar(escrever(tmp_path, "outro.txt", "Prazo de entrega: cinco dias."))
    rag.indexar(escrever(tmp_path, "preco.txt", "Preço da consulta: 100 reais."))
    rag.indexar(escrever(tmp_path, "preco.txt", "Preço da consulta: 200 reais."))
    textos = [r.trecho.texto for r in rag.buscar("preço da consulta")]
    assert textos == ["Preço da consulta: 200 reais."]
    assert rag.buscar("prazo de entrega")


def test_reindexar_sem_mudanca_mantem_os_trechos(tmp_path, banco):
    rag = criar(banco)
    arquivo = escrever(tmp_path, "a.txt", "Preço da consulta: 100 reais.")
    rag.indexar(arquivo)
    rag.indexar(arquivo)
    assert len(rag.buscar("preço da consulta")) == 1


def test_sem_trecho_relevante_nao_chama_o_modelo(tmp_path, banco):
    def proibido(*_):
        raise AssertionError("o modelo não deveria ser chamado")

    rag = RAG(EmbeddingsLexicos(), banco, proibido)
    assert rag.perguntar("qualquer coisa").texto == SEM_RESPOSTA
    rag.indexar(escrever(tmp_path, "gato.txt", "O gato dorme no telhado."))
    assert rag.perguntar("juros bancários").texto == SEM_RESPOSTA


def test_citacoes_inexistentes_sao_removidas_e_renumeradas(tmp_path, banco):
    rag = criar(banco, "Fato A [2]. Fato B [9]. Fato C [1, 2].")
    rag.indexar(escrever(tmp_path, "a.txt", "gato preto"))
    rag.indexar(escrever(tmp_path, "b.txt", "gato branco"))
    resposta = rag.perguntar("gato")
    assert resposta.texto == "Fato A [1]. Fato B . Fato C [2][1]."
    assert len(resposta.fontes) == 2


def test_qualidade_minima_da_busca():
    resultado = avaliar(EmbeddingsLexicos())
    assert resultado["acerto_top_3"] >= 0.8
    assert resultado["recusas_corretas"] == "1/1"


def test_idiomas_tem_os_mesmos_textos():
    assert TEXTOS["pt"].keys() == TEXTOS["en"].keys()
    assert ErroUsuario("formato", nome=".exe").texto("en") == "Unsupported format: .exe"


def test_exemplo_e_respostas_em_ingles(banco):
    rag = RAG(EmbeddingsLexicos(), banco, gerador_demonstracao)
    rag.indexar(Path("exemplos/en/workshop_manual.md"))
    resposta = rag.perguntar("How long is the warranty?", "en")
    assert resposta.texto.startswith("(demo mode") and "90-day warranty" in resposta.texto
    assert rag.perguntar("capital of Mongolia", "en").texto == TEXTOS["en"]["sem_resposta"]


def test_modelo_recebe_instrucoes_no_idioma(tmp_path, banco):
    pedidos = []

    def criar_resposta(**pedido):
        pedidos.append(pedido)
        return SimpleNamespace(output_text="100 [1]")

    cliente = SimpleNamespace(responses=SimpleNamespace(create=criar_resposta))
    rag = RAG(EmbeddingsLexicos(), banco, gerador_openai(cliente))
    rag.indexar(escrever(tmp_path, "a.txt", "price 100"))
    rag.perguntar("price", "en")
    assert "Answer in English" in pedidos[0]["instructions"]
    assert TEXTOS["en"]["sem_resposta"] in pedidos[0]["instructions"]
