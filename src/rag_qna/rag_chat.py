from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from dotenv import load_dotenv

from utils.load_env_var import load_env_var

load_dotenv()
from langchain.tools import tool
from langchain_core.utils.uuid import uuid7
from langchain_core.vectorstores import VectorStore
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from rag_qna.document_splitter import get_vector_store

OPENAI_API_KEY = load_env_var("OPENAI_API_KEY")
BASE_URL = load_env_var("OPENAI_API_URL")
MODEL = load_env_var("MODEL")
EMBEDDING_MODEL = load_env_var("EMBEDDING_MODEL")

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "prompt.txt").read_text(encoding="utf-8")
CHUNK_ANALYST_PROMPT = (Path(__file__).parent / "prompts" / "chunk_analyst_prompt.txt").read_text(encoding="utf-8")


def build_agent(vector_store: VectorStore):
    backend = StateBackend()

    @tool(parse_docstring=True)
    def search_documentation(query: str) -> str:
        """Search LangChain documentation and save matching chunks to the agent filesystem.

        Args:
            query: Natural language search query.

        Returns:
            File paths where retrieved chunks were saved under /retrieved/.
        """

        retrieved_docs = vector_store.similarity_search(query, k=4)
        # A uuid7 starts with a timestamp, so nearby searches would share its first characters.
        batch_id = uuid7().hex[-8:]
        uploads: list[tuple[str, bytes]] = []
        saved_paths: list[str] = []

        for index, doc in enumerate(retrieved_docs, start=1):
            path = f"/retrieved/{batch_id}/chunk_{index}.md"
            content = (
                f"# Source: {doc.metadata.get('source', 'unknown')}\n\n"
                f"{doc.page_content}"
            )
            uploads.append((path, content.encode("utf-8")))
            saved_paths.append(path)

        backend.upload_files(uploads)
        return (
                f"Saved {len(saved_paths)} documentation chunks:\n"
                + "\n".join(saved_paths)
        )

    return create_deep_agent(
        model=ChatOpenAI(model=MODEL, base_url=BASE_URL, api_key=OPENAI_API_KEY),
        tools=[search_documentation],
        backend=backend,
        system_prompt=SYSTEM_PROMPT,
        subagents=[
            {
                "name": "chunk-analyst",
                "description": (
                    "Analyze one retrieved documentation chunk file. "
                    "Pass the user question and a single file path under /retrieved/."
                ),
                "system_prompt": CHUNK_ANALYST_PROMPT,
            }
        ],
    )


def main() -> None:
    agent = build_agent(get_vector_store(EMBEDDING_MODEL))

    state = {"messages": []}
    print("This is an AI chat assistant with access to langchain documents. Press Ctrl+D to quit.")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user_input:
            continue

        try:
            # Passing the whole state back keeps the chat history and the retrieved files.
            state = agent.invoke(
                {**state, "messages": [*state["messages"], {"role": "user", "content": user_input}]}
            )
        except (OpenAIError, GoogleGenerativeAIError) as e:
            print("Error:", e)
            continue

        print("Agent:", state["messages"][-1].text)


if __name__ == "__main__":
    main()
