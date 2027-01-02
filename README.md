# rag-qna

A collection of simple chatbots and agents to learn about RAG and orchestration

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
cp example.env .env
```

Then fill in the API keys in `.env`:

- `OPENAI_API_KEY`: chat model, used by all agents
- `GEMINI_API_KEY`: embeddings, only used by the RAG chat
- `LANGSMITH_TRACING`: set this to "true" if you would like to use langsmith. Requires an API key (https://www.langchain.com/)
  - The `LANGSMITH_ENDPOINT` will need to be set according to which region your Langsmith account is associated with (https://docs.langchain.com/langsmith/cloud-regions#region-urls)

## Agents

Press Ctrl+D to quit any of them.

### AI chat

A basic command-line chat bot.

```sh
uv run ai-chat
```

To change its behaviour, edit `src/ai_chat/prompt.txt`.

### RAG AI chat

A chat bot that answers questions about LangChain from its documentation, based on the
[Deep Agents RAG tutorial](https://docs.langchain.com/oss/python/deepagents/rag).

```sh
uv run rag-qna
```

The first start embeds the documentation, which takes about 9 minutes because of the Gemini free tier's rate limit.
Embeddings are cached in `.cache/`, so later starts are fast. Delete that folder to pick up changed documentation.

To change its behaviour, edit the prompts in `src/rag_qna/prompts/`.
