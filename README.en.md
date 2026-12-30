# Chat with your documents (RAG)

**English** · [Português](README.md)

Upload PDF, text or Markdown files and ask questions. Answers use only the content of the files and cite the passage and page behind each piece of information. It works in Portuguese and English.

```mermaid
flowchart LR
    D[Documents] --> T[Passages] --> E[Embeddings] --> B[(Chroma or Pinecone)]
    P[Question] --> E2[Embedding] --> B
    B -->|relevant passages| M[Model] --> R[Answer with citations]
    B -->|nothing relevant| N[Not found]
```

## Getting started

Requires Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Choose the language in the sidebar. From the terminal:

```bash
python -m rag --lang en index exemplos/en
python -m rag --lang en ask "How long is the warranty?"
```

**Without `OPENAI_API_KEY`**, the project runs in demo mode: the search compares words instead of meaning, and the answer is just the closest passage.

## Vector database

- **Chroma** (default): saves to the `.chroma` folder, with no account or server.
- **Pinecone**: set `BANCO_VETORIAL=pinecone` and `PINECONE_API_KEY`. The index is created on the first run.

## Design decisions

- **Reindexing replaces:** uploading a file with the same name replaces the old version without duplicating passages.
- **Free refusals:** if no passage reaches the minimum similarity, the model is not called at all.
- **Checked citations:** a citation to a passage that does not exist is removed from the answer.

## Search evaluation

```bash
python -m avaliacao.avaliar
```

This measures how often the right passage is in the top 3 (`acerto_top_3`), its average rank (`mrr`) and whether off-topic questions are refused. The answer key in `avaliacao/perguntas.json` has only 10 questions about 2 fictional documents in Portuguese. It is there to catch regressions, not to claim quality on real documents, so replace it with your own questions.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They need no internet and no key. Pinecone is simulated.

## Limitations

- Scanned PDFs need OCR first.
- The minimum similarity (0.25 with OpenAI) is a starting point. Tune it by running the evaluation on your own documents.
- Users are not separated: anyone with access to the app can query every indexed document.

## License

[MIT](LICENSE): you may use, modify and distribute the code as long as you keep the copyright notice.
