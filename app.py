"""Interface web: streamlit run app.py"""

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.pipeline import criar_rag

load_dotenv()
st.set_page_config(page_title="Converse com seus documentos", page_icon="📚")
st.title("Converse com seus documentos")


@st.cache_resource
def obter_rag():
    return criar_rag()


rag = obter_rag()
if not os.getenv("OPENAI_API_KEY"):
    st.info("Modo demonstração: sem OPENAI_API_KEY, mostro só o trecho mais parecido.")


def mostrar(mensagem: dict) -> None:
    with st.chat_message(mensagem["autor"]):
        st.markdown(mensagem["texto"])
        for numero, fonte in enumerate(mensagem.get("fontes", []), start=1):
            with st.expander(f"[{numero}] {fonte.trecho.fonte}, página {fonte.trecho.pagina}"):
                st.text(fonte.trecho.texto)


with st.sidebar:
    enviados = st.file_uploader(
        "Adicione documentos", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Indexar", disabled=not enviados):
        for enviado in enviados:
            with tempfile.TemporaryDirectory() as pasta:
                caminho = Path(pasta) / f"arquivo{Path(enviado.name).suffix.lower()}"
                caminho.write_bytes(enviado.getvalue())
                try:
                    total = rag.indexar(caminho, enviado.name)
                    st.success(f"{enviado.name}: {total} trechos")
                except Exception as erro:
                    st.error(f"{enviado.name}: {erro}")

historico = st.session_state.setdefault("historico", [])
for mensagem in historico:
    mostrar(mensagem)

if pergunta := st.chat_input("Pergunte algo sobre os documentos"):
    historico.append({"autor": "user", "texto": pergunta})
    mostrar(historico[-1])
    try:
        with st.spinner("Procurando nos documentos"):
            resposta = rag.perguntar(pergunta)
    except Exception as erro:
        st.error(f"Não consegui responder: {erro}")
    else:
        historico.append({"autor": "assistant", "texto": resposta.texto, "fontes": resposta.fontes})
        mostrar(historico[-1])
