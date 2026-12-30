"""Uso / usage: python -m rag [--idioma pt|en] indexar PASTA | perguntar "..." """

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .documentos import EXTENSOES
from .idiomas import IDIOMAS, ErroUsuario, traduzir
from .pipeline import criar_rag


def listar(caminhos: list[Path], idioma: str) -> list[tuple[Path, str]]:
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
            sys.exit(traduzir(idioma, "nao_encontrado", nome=caminho))
    return arquivos


def main() -> None:
    load_dotenv()
    analisador = argparse.ArgumentParser(prog="rag", description=__doc__)
    analisador.add_argument(
        "--idioma", "--lang", choices=IDIOMAS, default=os.getenv("IDIOMA") or "pt"
    )
    comandos = analisador.add_subparsers(dest="comando", required=True)
    comandos.add_parser("indexar", aliases=["index"]).add_argument("caminhos", nargs="+", type=Path)
    comandos.add_parser("perguntar", aliases=["ask"]).add_argument("pergunta")
    args = analisador.parse_args()
    if args.idioma not in IDIOMAS:
        analisador.error("IDIOMA: pt | en")
    rag = criar_rag()
    if args.comando in ("indexar", "index"):
        for arquivo, nome in listar(args.caminhos, args.idioma):
            try:
                total = rag.indexar(arquivo, nome)
                print(traduzir(args.idioma, "trechos", nome=nome, total=total))
            except ErroUsuario as erro:
                motivo = erro.texto(args.idioma)
                print(traduzir(args.idioma, "ignorado", nome=nome, erro=motivo), file=sys.stderr)
        return
    resposta = rag.perguntar(args.pergunta, args.idioma)
    print(resposta.texto)
    for numero, fonte in enumerate(resposta.fontes, start=1):
        trecho = fonte.trecho
        pagina = f"{traduzir(args.idioma, 'pagina')} {trecho.pagina}"
        print(f"\n[{numero}] {trecho.fonte}, {pagina} ({fonte.similaridade:.2f})")


if __name__ == "__main__":
    main()
