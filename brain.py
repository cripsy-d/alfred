"""Gemini Interactions API conversation layer for Alfred."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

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

_TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "get_system_status": get_system_status,
    "open_application": open_application,
    "search_files": search_files,
    "create_folder": create_folder,
    "move_file": move_file,
}

# Interactions uses explicit JSON Schema declarations for client-side functions.
_TOOLS = [
    {
        "type": "function",
        "name": "get_system_status",
        "description": "Check CPU, memory, and battery status.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "type": "function",
        "name": "open_application",
        "description": "Open a desktop application by name.",
        "parameters": {
            "type": "object",
            "properties": {"app_name": {"type": "string", "description": "Application name, such as browser, notepad, code, or calculator."}},
            "required": ["app_name"],
        },
    },
    {
        "type": "function",
        "name": "search_files",
        "description": "Search file names under Desktop, Documents, or Downloads.",
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "Text to find in file names."},
                "folder": {"type": "string", "enum": ["Desktop", "Documents", "Downloads"], "description": "Folder to search; defaults to Desktop."},
            },
            "required": ["keyword"],
        },
    },
    {
        "type": "function",
        "name": "create_folder",
        "description": "Create a folder inside Desktop, Documents, or Downloads.",
        "parameters": {
            "type": "object",
            "properties": {
                "folder_name": {"type": "string", "description": "Simple folder name, without a path."},
                "location": {"type": "string", "enum": ["Desktop", "Documents", "Downloads"], "description": "Parent folder; defaults to Desktop."},
            },
            "required": ["folder_name"],
        },
    },
    {
        "type": "function",
        "name": "move_file",
        "description": "Move a file from Desktop, Documents, or Downloads to one of those folders.",
        "parameters": {
            "type": "object",
            "properties": {
                "source_path": {"type": "string", "description": "Full path of the source file."},
                "destination_folder": {"type": "string", "enum": ["Desktop", "Documents", "Downloads"]},
            },
            "required": ["source_path", "destination_folder"],
        },
    },
]

_client: Any = None
_previous_interaction_id: str | None = None
_client_error: str | None = None


def _get_client() -> Any:
    global _client, _client_error
    if _client is not None:
        return _client
    if _client_error:
        raise RuntimeError(_client_error)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "..." or api_key.lower() in {"your_api_key", "your_gemini_api_key"}:
        _client_error = "GEMINI_API_KEY is not configured. Add your Gemini API key to .env."
        raise RuntimeError(_client_error)

    try:
        from google import genai

        _client = genai.Client(api_key=api_key)
        return _client
    except Exception as exc:
        _client_error = f"Could not initialize Gemini: {exc}"
        raise RuntimeError(_client_error) from exc


def _execute_tool(name: str, arguments: Any) -> str:
    """Run only one of Alfred's locally registered, constrained functions."""
    function = _TOOL_FUNCTIONS.get(name)
    if function is None:
        return f"Tool {name!r} is not available."
    if not isinstance(arguments, dict):
        return "The tool arguments were invalid."
    try:
        result = function(**arguments)
        return str(result)
    except Exception as exc:
        return f"Tool failed: {exc}"


def ask_alfred(user_text: str) -> str:
    """Send a message to Gemini, execute requested local tools, and return speech text."""
    global _previous_interaction_id
    if not user_text or not user_text.strip():
        return "I didn't quite catch that, Sir."

    try:
        client = _get_client()
        model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        interaction_input: Any = user_text.strip()
        interaction = None

        # Function calls are returned as steps; send their results back so Gemini
        # can produce a natural-language confirmation for the user.
        for _ in range(5):
            request: dict[str, Any] = {
                "model": model,
                "input": interaction_input,
                "system_instruction": ALFRED_PROMPT,
                "tools": _TOOLS,
            }
            if _previous_interaction_id:
                request["previous_interaction_id"] = _previous_interaction_id
            interaction = client.interactions.create(**request)
            function_results = []
            for step in interaction.steps or []:
                if step.type == "function_call":
                    function_results.append(
                        {
                            "type": "function_result",
                            "name": step.name,
                            "call_id": step.id,
                            "result": [{
                                "type": "text",
                                "text": _execute_tool(step.name, step.arguments),
                            }],
                        }
                    )
            if not function_results:
                break
            _previous_interaction_id = interaction.id
            interaction_input = function_results
        else:
            return "I couldn’t complete that tool request, Sir. Please try a simpler instruction."

        if interaction is None:
            return "I’m afraid I couldn’t form a reply just then, Sir. Please try again."
        _previous_interaction_id = interaction.id
        answer = getattr(interaction, "output_text", None)
        if answer and answer.strip():
            return answer.strip()
        return "I’m afraid I couldn’t form a reply just then, Sir. Please try again."
    except Exception as exc:
        return f"My apologies, Sir. The cloud assistant is unavailable: {exc}"
