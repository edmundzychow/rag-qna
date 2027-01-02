# rag-qna

A command-line chat bot that answers questions about LangChain from its documentation (RAG).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
cp example.env .env
```

Then set `OPENAI_API_KEY` (chat) and `GEMINI_API_KEY` (embeddings) in `.env`.

## Run

```sh
uv run rag-qna
```

The first start embeds the documentation, which takes several minutes on the Gemini free tier. Embeddings are
cached in `.cache/`, so later starts are fast. Delete that folder to pick up changed documentation.

Press Ctrl+D to quit. To change the bot's behaviour, edit `src/rag_qna/prompts/prompt.txt`.
