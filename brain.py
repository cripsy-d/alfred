"""Gemini-backed conversation layer for Alfred."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tools import (
    create_folder,
    get_system_status,
    move_file,
    open_application,
    search_files,
)


def _load_env_file() -> None:
    """Load simple KEY=VALUE entries without overriding the process environment."""
    env_file = Path(__file__).with_name(".env")
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_env_file()

ALFRED_PROMPT = """
You are Alfred, a composed and capable voice assistant. Address the user politely,
with occasional understated British wit. Keep spoken replies concise and natural.
Use the provided tools when asked to inspect the system, launch applications, or
manage files. Never claim a tool action succeeded unless its result confirms it.
""".strip()

_TOOL_FUNCTIONS = [
    get_system_status,
    open_application,
    search_files,
    create_folder,
    move_file,
]
_client: Any = None
_chat: Any = None
_chat_error: str | None = None


def _get_chat() -> Any:
    global _client, _chat, _chat_error
    if _chat is not None:
        return _chat
    if _chat_error:
        raise RuntimeError(_chat_error)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "..." or api_key.lower() in {"your_api_key", "your_gemini_api_key"}:
        _chat_error = "GEMINI_API_KEY is not configured. Add your Gemini API key to the GEMINI_API_KEY entry in .env."
        raise RuntimeError(_chat_error)

    try:
        from google import genai
        from google.genai import types

        _client = genai.Client(api_key=api_key)
        _chat = _client.chats.create(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            config=types.GenerateContentConfig(
                system_instruction=ALFRED_PROMPT,
                tools=_TOOL_FUNCTIONS,
                temperature=0.5,
            ),
        )
        return _chat
    except Exception as exc:
        _chat_error = f"Could not initialize Gemini: {exc}"
        raise RuntimeError(_chat_error) from exc


def ask_alfred(user_text: str) -> str:
    """Send a user message to Gemini and return a spoken-friendly response."""
    if not user_text or not user_text.strip():
        return "I didn't quite catch that, Sir."
    try:
        response = _get_chat().send_message(user_text.strip())
        answer = getattr(response, "text", None)
        if answer and answer.strip():
            return answer.strip()
        return "I’m afraid I couldn’t form a reply just then, Sir. Please try again."
    except Exception as exc:
        return f"My apologies, Sir. The cloud assistant is unavailable: {exc}"
