"""Uso: python -m rag indexar PASTA_OU_ARQUIVO... | python -m rag perguntar "..." """

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .documentos import EXTENSOES
from .pipeline import criar_rag


def listar(caminhos: list[Path]) -> list[tuple[Path, str]]:
    """Devolve cada arquivo com um nome que o distingue de outros de mesmo nome."""
    arquivos = []
    for caminho in caminhos:
        if caminho.is_dir():
            arquivos += [
                (a, a.relative_to(caminho).as_posix())
                for a in sorted(caminho.rglob("*"))
                if a.is_file() and a.suffix.lower() in EXTENSOES
            ]
        elif caminho.is_file():
            arquivos.append((caminho, caminho.name))
        else:
            sys.exit(f"Não encontrado: {caminho}")
    return arquivos


def main() -> None:
    load_dotenv()
    analisador = argparse.ArgumentParser(prog="rag")
    comandos = analisador.add_subparsers(dest="comando", required=True)
    comandos.add_parser("indexar").add_argument("caminhos", nargs="+", type=Path)
    comandos.add_parser("perguntar").add_argument("pergunta")
    args = analisador.parse_args()
    rag = criar_rag()
    if args.comando == "indexar":
        for arquivo, nome in listar(args.caminhos):
            try:
                print(f"{nome}: {rag.indexar(arquivo, nome)} trechos")
            except ValueError as erro:
                print(f"{nome}: ignorado ({erro})", file=sys.stderr)
        return
    resposta = rag.perguntar(args.pergunta)
    print(resposta.texto)
    for numero, fonte in enumerate(resposta.fontes, start=1):
        trecho = fonte.trecho
        print(f"\n[{numero}] {trecho.fonte}, página {trecho.pagina} ({fonte.similaridade:.2f})")


if __name__ == "__main__":
    main()
