"""Interface web / web interface: streamlit run app.py"""

import logging
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.idiomas import ErroUsuario, traduzir
from rag.pipeline import criar_rag

load_dotenv()
st.set_page_config(page_title="RAG", page_icon="📚")
registro = logging.getLogger("rag")

NOMES = {"pt": "Português", "en": "English"}
with st.sidebar:
    idioma = st.radio(
        "Idioma / Language",
        list(NOMES),
        index=1 if os.getenv("IDIOMA") == "en" else 0,
        format_func=NOMES.get,
        horizontal=True,
    )


def t(chave: str, **dados) -> str:
    return traduzir(idioma, chave, **dados)


@st.cache_resource
def obter_rag():
    return criar_rag()


def mostrar(mensagem: dict) -> None:
    with st.chat_message(mensagem["autor"]):
        st.markdown(mensagem["texto"])
        for numero, fonte in enumerate(mensagem.get("fontes", []), start=1):
            trecho = fonte.trecho
            with st.expander(f"[{numero}] {trecho.fonte}, {t('pagina')} {trecho.pagina}"):
                st.text(trecho.texto)


def explicar(erro: Exception) -> str:
    if isinstance(erro, ErroUsuario):
        return erro.texto(idioma)
    registro.exception("falha", exc_info=erro)
    return t("falha")


rag = obter_rag()
st.title(t("titulo"))
if not os.getenv("OPENAI_API_KEY"):
    st.info(t("aviso_demonstracao"))

with st.sidebar:
    enviados = st.file_uploader(
        t("adicionar"), type=["pdf", "txt", "md"], accept_multiple_files=True, key="arquivos"
    )
    if st.button(t("indexar"), disabled=not enviados, key="indexar"):
        for enviado in enviados:
            with tempfile.TemporaryDirectory() as pasta:
                caminho = Path(pasta) / f"arquivo{Path(enviado.name).suffix.lower()}"
                caminho.write_bytes(enviado.getvalue())
                try:
                    total = rag.indexar(caminho, enviado.name)
                    st.success(t("trechos", nome=enviado.name, total=total))
                except Exception as erro:
                    st.error(f"{enviado.name}: {explicar(erro)}")

historico = st.session_state.setdefault("historico", [])
for mensagem in historico:
    mostrar(mensagem)

if pergunta := st.chat_input(t("perguntar"), key="pergunta"):
    historico.append({"autor": "user", "texto": pergunta})
    mostrar(historico[-1])
    try:
        with st.spinner(t("procurando")):
            resposta = rag.perguntar(pergunta, idioma)
    except Exception as erro:
        st.error(explicar(erro))
    else:
        historico.append({"autor": "assistant", "texto": resposta.texto, "fontes": resposta.fontes})
        mostrar(historico[-1])
