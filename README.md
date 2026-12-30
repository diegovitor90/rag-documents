# Converse com seus documentos (RAG)

[English](README.en.md) · **Português**

Envie PDFs, textos ou arquivos Markdown e faça perguntas. A resposta usa só o conteúdo dos arquivos e cita o trecho e a página de onde veio cada informação.

```mermaid
flowchart LR
    D[Documentos] --> T[Trechos] --> E[Embeddings] --> B[(Chroma ou Pinecone)]
    P[Pergunta] --> E2[Embedding] --> B
    B -->|trechos relevantes| M[Modelo] --> R[Resposta com citações]
    B -->|nada relevante| N[Não encontrei]
```

## Como rodar

Requer Python 3.11 ou mais novo.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Pelo terminal:

```bash
python -m rag indexar exemplos
python -m rag perguntar "Qual é a garantia dos serviços?"
```

Para usar em inglês, escolha o idioma na barra lateral ou acrescente `--idioma en` antes do comando: `python -m rag --idioma en perguntar "How long is the warranty?"`. A pasta `exemplos/en` tem um documento em inglês.

**Sem `OPENAI_API_KEY`**, o projeto roda em modo demonstração: a busca compara palavras em vez de significado e a resposta é só o trecho mais parecido.

## Banco vetorial

- **Chroma** (padrão): grava na pasta `.chroma`, sem conta nem servidor.
- **Pinecone**: defina `BANCO_VETORIAL=pinecone` e `PINECONE_API_KEY`. O índice é criado na primeira execução.

## Decisões de projeto

- **Reindexar substitui:** enviar de novo um arquivo com o mesmo nome troca a versão antiga, sem duplicar trechos.
- **Recusa sem gastar:** se nenhum trecho passa da similaridade mínima, o modelo nem é chamado.
- **Citações conferidas:** citação a um trecho que não existe é removida da resposta.

## Avaliação da busca

```bash
python -m avaliacao.avaliar
```

O comando mede quantas vezes o trecho certo aparece entre os 3 primeiros (`acerto_top_3`), a posição média dele (`mrr`) e se perguntas fora do assunto são recusadas. O gabarito em `avaliacao/perguntas.json` tem só 10 perguntas sobre 2 documentos fictícios em português. Serve para detectar regressões, não para afirmar qualidade em documentos reais: troque pelas suas perguntas.

## Testes

```bash
pip install -r requirements-dev.txt
pytest
```

Rodam sem internet e sem chave. O Pinecone é simulado.

## Limitações

- PDF escaneado precisa de OCR antes.
- A similaridade mínima (0,25 com a OpenAI) é um ponto de partida. Ajuste com a avaliação nos seus documentos.
- Não há separação por usuário: quem acessa o aplicativo consulta todos os documentos indexados.

## Licença

[MIT](LICENSE): você pode usar, modificar e distribuir o código, desde que mantenha o aviso de autoria.
