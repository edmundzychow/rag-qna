# rag-qna

A basic command-line AI chat bot.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
cp example.env .env
```

Then set `OPENAI_API_KEY` in `.env`.

## Run

```sh
uv run rag-qna
```

Press Ctrl+D to quit. To change the bot's behaviour, edit `src/rag_qna/prompt.txt`.
