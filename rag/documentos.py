"""Leitura de arquivos e divisão em trechos."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

EXTENSOES = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class Trecho:
    id: str
    texto: str
    fonte: str
    pagina: int


def ler_paginas(caminho: Path) -> list[str]:
    extensao = caminho.suffix.lower()
    if extensao not in EXTENSOES:
        raise ValueError(f"Formato não suportado: {extensao or caminho.name}")
    if extensao == ".pdf":
        from pypdf import PdfReader

        return [pagina.extract_text() or "" for pagina in PdfReader(caminho).pages]
    return [caminho.read_text(encoding="utf-8-sig", errors="replace")]


def dividir_texto(texto: str, tamanho: int = 400, sobreposicao: int = 60) -> list[str]:
    """Divide em trechos de até `tamanho` caracteres, cortando de preferência em fim de frase."""
    if not 0 <= sobreposicao < tamanho // 2:
        raise ValueError("A sobreposição deve ser menor que metade do tamanho.")
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto).strip()
    trechos, inicio = [], 0
    while inicio < len(texto):
        fim = min(inicio + tamanho, len(texto))
        if fim < len(texto):
            minimo = inicio + tamanho // 2
            for separador in ("\n#", "\n\n", ". ", "\n", " "):
                corte = texto.rfind(separador, minimo, fim)
                if corte != -1:
                    # Título de Markdown fica com o texto que vem depois dele.
                    fim = corte + (1 if separador == "\n#" else len(separador))
                    break
        trecho = texto[inicio:fim].strip()
        if trecho:
            trechos.append(trecho)
        if fim >= len(texto):
            break
        proximo = fim - sobreposicao
        # Recomeça no início de uma palavra.
        espaco = texto.find(" ", proximo, fim)
        inicio = espaco + 1 if sobreposicao and espaco != -1 else proximo
    return trechos


def preparar(caminho: Path, nome: str | None = None) -> list[Trecho]:
    fonte = nome or caminho.name
    trechos = []
    for pagina, texto in enumerate(ler_paginas(caminho), start=1):
        for indice, parte in enumerate(dividir_texto(texto)):
            chave = f"{fonte}|{pagina}|{indice}|{parte}"
            identificador = hashlib.sha256(chave.encode()).hexdigest()[:32]
            trechos.append(Trecho(identificador, parte, fonte, pagina))
    if not trechos:
        raise ValueError(f"Nenhum texto encontrado em {fonte}. PDF escaneado precisa de OCR.")
    return trechos
