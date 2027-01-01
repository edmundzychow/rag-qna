import os
from pathlib import Path
from typing import TypedDict, Literal

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from utils.load_env_var import load_env_var

load_dotenv()

class Message(TypedDict):
    role: Literal["developer","user", "assistant"]
    content: str

API_KEY = load_env_var("OPENAI_API_KEY")
BASE_URL = load_env_var("OPENAI_API_URL")
MODEL = load_env_var("MODEL")

prompt_path = Path(__file__).parent / "prompt.txt"

if not prompt_path.is_file():
    raise FileNotFoundError(f"Missing prompt file: {prompt_path.resolve()}")

SYSTEM_PROMPT = prompt_path.read_text(encoding="utf-8")


client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY
)


def main() -> None:
    messages: list[Message] = [{"role": "developer", "content": SYSTEM_PROMPT}]
    print("This is an AI chat assistant named Claus. Press Ctrl+D to quit.")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user_input:
            continue
        messages.append({"role": "user", "content": user_input})

        try:
            response = client.chat.completions.create(model=MODEL, messages=messages)
        except OpenAIError as e:
            messages.pop()
            print("Error:", e)
            continue

        content = response.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": content})
        print("Claus:", content)


if __name__ == "__main__":
    main()
