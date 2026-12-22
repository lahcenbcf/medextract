"""
Multi-provider LLM adapter for MedExtract-IA correction, classification & translation.

Supports Google Gemini, Anthropic Claude, OpenAI, Groq, Mistral AI, and OpenRouter
while keeping Gemini responseSchema inputs and JSON output shapes uniform for callers.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple


OPENAI_COMPAT_BASE_URLS: Dict[str, Optional[str]] = {
    "openai": None,
    "groq": "https://api.groq.com/openai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

_GEMINI_TYPE_MAP = {
    "OBJECT": "object",
    "ARRAY": "array",
    "STRING": "string",
    "BOOLEAN": "boolean",
    "INTEGER": "integer",
    "NUMBER": "number",
}


def gemini_schema_to_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Convert Gemini's uppercase OpenAPI 3.0 schema dict into standard JSON Schema."""
    if not isinstance(schema, dict):
        return schema

    raw_type = str(schema.get("type", "OBJECT")).upper()
    json_type = _GEMINI_TYPE_MAP.get(raw_type, raw_type.lower())
    out: Dict[str, Any] = {}

    if schema.get("nullable"):
        out["type"] = [json_type, "null"]
    else:
        out["type"] = json_type

    if "description" in schema:
        out["description"] = schema["description"]
    if "enum" in schema:
        out["enum"] = schema["enum"]

    if "properties" in schema and isinstance(schema["properties"], dict):
        out["properties"] = {
            k: gemini_schema_to_json_schema(v)
            for k, v in schema["properties"].items()
        }
    if "required" in schema:
        out["required"] = list(schema["required"])
    if "items" in schema:
        out["items"] = gemini_schema_to_json_schema(schema["items"])

    return out


def _wrap_schema_if_array(schema: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """
    OpenAI json_object and Anthropic tool input_schema require a root 'object'.
    Top-level arrays are wrapped in `{"items": [...]}` and unwrapped on return.
    """
    converted = gemini_schema_to_json_schema(schema)
    if converted.get("type") == "array":
        return (
            {
                "type": "object",
                "properties": {"items": converted},
                "required": ["items"],
            },
            True,
        )
    return converted, False


def contents_to_messages(contents: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Convert Gemini `contents` ([{role, parts:[{text}]}]) to standard messages."""
    messages: List[Dict[str, str]] = []
    for item in contents or []:
        raw_role = str(item.get("role") or "user").lower()
        role = "assistant" if raw_role in ("model", "assistant") else "user"
        parts = item.get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        if text.strip():
            messages.append({"role": role, "content": text})
    if not messages:
        messages.append({"role": "user", "content": ""})
    return messages


def _unwrap_json_payload(raw_text: str, wrapped: bool) -> str:
    """If an array payload was wrapped in `{"items": [...]}`, unwrap back to JSON array."""
    if not wrapped:
        return raw_text
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            return json.dumps(parsed["items"], ensure_ascii=False)
    except Exception:
        pass
    return raw_text


# ─── Anthropic ─────────────────────────────────────────────────────────
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"

# Model ids offered to the UI, best first. Never date-suffixed.
ANTHROPIC_MODELS: List[str] = [
    "claude-opus-5-5",
    "claude-fable-5-2",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
]

# Models that reject temperature/top_p/top_k and forced tool_choice (400), and
# take adaptive thinking. Older ids (claude-3…, claude-sonnet-4…, claude-haiku-4…)
# keep the legacy request shape.
_MODERN_ANTHROPIC_PREFIXES: Tuple[str, ...] = (
    "claude-opus-5",
    "claude-fable-5",
    "claude-sonnet-5",
    "claude-haiku-5",
    "claude-opus-4-7",
    "claude-opus-4-8",
)

_STRUCTURED_TOOL_NAME = "emit_structured_output"


def _is_modern_anthropic(model: str) -> bool:
    return (model or "").strip().lower().startswith(_MODERN_ANTHROPIC_PREFIXES)


# Token usage of the most recent Anthropic call made on this thread. Kept out
# of the `-> str` return so no existing caller changes.
_usage_local = threading.local()

# Request-scoped running total. A ContextVar holding a MUTABLE dict: LangGraph /
# FastAPI copy the context into worker threads, and the copy still points at
# the same dict, so calls made on any of those threads add to one total.
_usage_accumulator: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "anthropic_usage_accumulator", default=None
)
_usage_lock = threading.Lock()

_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


def _empty_usage(model: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {k: 0 for k in _USAGE_FIELDS}
    out["model"] = model
    return out


def get_last_usage() -> Optional[Dict[str, Any]]:
    """Usage of the last Anthropic call on this thread (None if none yet)."""
    usage = getattr(_usage_local, "usage", None)
    return dict(usage) if usage else None


def start_usage_accumulator() -> Dict[str, Any]:
    """Begin summing Anthropic usage for the current request; returns the live total."""
    acc = _empty_usage()
    acc["calls"] = 0
    _usage_accumulator.set(acc)
    return acc


def get_accumulated_usage() -> Optional[Dict[str, Any]]:
    """Summed usage since start_usage_accumulator() (None if not started or no call)."""
    acc = _usage_accumulator.get()
    if not acc or not acc.get("calls"):
        return None
    return dict(acc)


def _record_usage(model: str, resp: Any) -> None:
    usage = _empty_usage(model)
    raw = getattr(resp, "usage", None)
    for k in _USAGE_FIELDS:
        usage[k] = int(getattr(raw, k, 0) or 0) if raw is not None else 0
    _usage_local.usage = usage
    acc = _usage_accumulator.get()
    if acc is not None:
        with _usage_lock:
            for k in _USAGE_FIELDS:
                acc[k] = int(acc.get(k) or 0) + usage[k]
            acc["calls"] = int(acc.get("calls") or 0) + 1
            models = acc.get("model")
            if not models:
                acc["model"] = model
            elif model not in str(models).split(","):
                acc["model"] = f"{models},{model}"


def _call_anthropic(
    system_prompt: str,
    contents: List[Dict[str, Any]],
    *,
    api_key: str,
    model: Optional[str] = None,
    response_schema: Optional[Dict[str, Any]] = None,
    effort: str = "high",
    messages: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """`messages` (optional): ready Anthropic messages (e.g. with image blocks)
    used as-is instead of converting `contents`."""
    import anthropic

    resolved_model = (model or DEFAULT_ANTHROPIC_MODEL).strip()
    _usage_local.usage = None  # reset: a failed call must not report stale usage

    key = (api_key or os.getenv("ANTHROPIC_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    client = anthropic.Anthropic(api_key=key)
    if messages is None:
        messages = contents_to_messages(contents)
    modern = _is_modern_anthropic(resolved_model)

    effective_system = system_prompt or ""
    if modern and response_schema is not None:
        # Forced tool_choice is rejected by these models → steer from the prompt.
        effective_system = (
            f"{effective_system}\n\n"
            f"Tu DOIS répondre en appelant l'outil « {_STRUCTURED_TOOL_NAME} » "
            "exactement une fois, avec le résultat complet."
        ).strip()

    if modern:
        max_tokens = 32000
    else:
        # Older Claude 3 models cap at 4096 output tokens; 3.5+ accept 8192+.
        max_tokens = 4096 if re.search(r"claude-3-(opus|sonnet|haiku)-20240[23]", resolved_model) else 8192

    kwargs: Dict[str, Any] = {
        "model": resolved_model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if modern:
        kwargs["thinking"] = {"type": "adaptive"}
        # Opus 5.5 defaults to medium effort; corrections need the thorough setting.
        # Light jobs (exam cutting) pass effort="low".
        kwargs["output_config"] = {"effort": effort or "high"}
    else:
        kwargs["temperature"] = 0.2
    if effective_system:
        # Stable house prompt first → cacheable prefix.
        kwargs["system"] = [
            {
                "type": "text",
                "text": effective_system,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    wrapped = False
    if response_schema is not None:
        tool_schema, wrapped = _wrap_schema_if_array(response_schema)
        kwargs["tools"] = [
            {
                "name": _STRUCTURED_TOOL_NAME,
                "description": "Return the structured JSON result strictly matching the schema.",
                "input_schema": tool_schema,
            }
        ]
        kwargs["tool_choice"] = (
            {"type": "auto"}
            if modern
            else {"type": "tool", "name": _STRUCTURED_TOOL_NAME}
        )

    if modern:
        # Streaming so long answers (32k max_tokens + thinking) never hit the
        # SDK's HTTP timeout.
        with client.messages.stream(**kwargs) as stream:
            resp = stream.get_final_message()
    else:
        try:
            resp = client.messages.create(**kwargs)
        except Exception as exc:
            # Retry once with 4096 if model rejects 8192 max_tokens
            if max_tokens > 4096 and "max_tokens" in str(exc).lower():
                kwargs["max_tokens"] = 4096
                resp = client.messages.create(**kwargs)
            else:
                raise

    _record_usage(resolved_model, resp)

    stop_reason = getattr(resp, "stop_reason", None)
    if stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        category = getattr(details, "category", None) if details is not None else None
        raise RuntimeError(
            f"Claude ({resolved_model}) a refusé la requête"
            + (f" (catégorie : {category})" if category else "")
        )
    if stop_reason == "max_tokens":
        raise RuntimeError(
            f"Réponse de Claude ({resolved_model}) tronquée : limite de "
            f"{kwargs['max_tokens']} tokens de sortie atteinte. Envoyez moins de "
            "questions par requête."
        )

    if response_schema is not None:
        for block in getattr(resp, "content", []) or []:
            if getattr(block, "type", None) == "tool_use":
                payload = getattr(block, "input", {})
                if wrapped and isinstance(payload, dict) and "items" in payload:
                    return json.dumps(payload["items"], ensure_ascii=False)
                return json.dumps(payload, ensure_ascii=False)

    # No tool call (tool_choice auto) or plain text request → text, parsed as
    # JSON by the caller; unwrap {"items": [...]} if the schema was wrapped.
    parts: List[str] = []
    for block in getattr(resp, "content", []) or []:
        if getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", ""))
    raw = "".join(parts)
    return _unwrap_json_payload(raw, wrapped)


def anthropic_image_to_text(
    system_prompt: str,
    image_bytes: bytes,
    *,
    api_key: str,
    model: str,
    prompt: str = "",
    media_type: str = "image/jpeg",
    effort: str = "low",
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    One image + prompt → plain text, through the same request path as
    _call_anthropic (modern models: adaptive thinking, streaming, no
    temperature, `effort`; no response schema).

    Returns (text, usage) where usage is this call's
    {input_tokens, output_tokens, cache_*, model} (None if unavailable).
    The key is never logged.
    """
    import base64

    content: List[Dict[str, Any]] = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": base64.standard_b64encode(image_bytes).decode("ascii"),
            },
        }
    ]
    if prompt:
        content.append({"type": "text", "text": prompt})
    text = _call_anthropic(
        system_prompt,
        [],
        api_key=api_key,
        model=model,
        response_schema=None,
        effort=effort,
        messages=[{"role": "user", "content": content}],
    )
    return text, get_last_usage()


def _call_openai_compatible(
    provider: str,
    system_prompt: str,
    contents: List[Dict[str, Any]],
    *,
    api_key: str,
    model: Optional[str] = None,
    response_schema: Optional[Dict[str, Any]] = None,
) -> str:
    from openai import OpenAI

    env_fallback = {
        "openai": os.getenv("OPENAI_API_KEY", ""),
        "groq": os.getenv("GROQ_API_KEY", ""),
        "mistral": os.getenv("MISTRAL_API_KEY", ""),
        "openrouter": os.getenv("OPENROUTER_API_KEY", ""),
    }.get(provider, "")
    key = (api_key or env_fallback).strip()
    if not key:
        raise RuntimeError(f"API key not configured for provider: {provider}")

    default_models = {
        "openai": "gpt-4o",
        "groq": "llama-3.3-70b-versatile",
        "mistral": "mistral-large-latest",
        "openrouter": "openai/gpt-4o-mini",
    }
    resolved_model = (model or default_models.get(provider, "gpt-4o")).strip()
    base_url = OPENAI_COMPAT_BASE_URLS[provider]
    client = OpenAI(
        api_key=key,
        timeout=110.0,
        **({"base_url": base_url} if base_url else {}),
    )

    chat_messages: List[Dict[str, str]] = []
    effective_system = system_prompt or ""
    wrapped = False

    if response_schema is not None:
        target_schema, wrapped = _wrap_schema_if_array(response_schema)
        schema_str = json.dumps(target_schema, ensure_ascii=False)
        effective_system = (
            f"{effective_system}\n\n"
            "INSTRUCTION DE FORMAT OBLIGATOIRE :\n"
            "Réponds UNIQUEMENT avec un objet JSON valide (sans texte ni bloc Markdown autour) "
            f"conforme au schéma JSON suivant :\n{schema_str}"
        ).strip()

    if effective_system:
        chat_messages.append({"role": "system", "content": effective_system})
    chat_messages.extend(contents_to_messages(contents))

    is_reasoning = bool(re.match(r"^(o1|o3|o4|gpt-5)\b", resolved_model, re.I))
    kwargs: Dict[str, Any] = {
        "model": resolved_model,
        "messages": chat_messages,
    }
    if not is_reasoning:
        kwargs["temperature"] = 0.2
    if response_schema is not None:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:
        # Some OpenRouter/custom models reject response_format=json_object
        if "response_format" in kwargs and "response_format" in str(exc).lower():
            kwargs.pop("response_format", None)
            resp = client.chat.completions.create(**kwargs)
        else:
            raise

    raw = (resp.choices[0].message.content or "") if resp.choices else ""
    return _unwrap_json_payload(raw, wrapped)


def dispatch_llm_generate(
    system_prompt: str,
    contents: List[Dict[str, Any]],
    *,
    gemini_fn: Callable[..., str],
    web_search: bool = False,
    response_schema: Optional[Dict[str, Any]] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """Route generation to the configured provider (`gemini`, `anthropic`, `openai`, `groq`, `mistral`, `openrouter`)."""
    normalized_provider = (provider or "gemini").strip().lower() or "gemini"

    if normalized_provider == "gemini":
        return gemini_fn(
            system_prompt,
            contents,
            web_search=web_search,
            response_schema=response_schema,
            model=model,
            api_key=api_key,
        )

    if normalized_provider == "anthropic":
        return _call_anthropic(
            system_prompt,
            contents,
            api_key=api_key or "",
            model=model,
            response_schema=response_schema,
        )

    if normalized_provider in OPENAI_COMPAT_BASE_URLS:
        return _call_openai_compatible(
            normalized_provider,
            system_prompt,
            contents,
            api_key=api_key or "",
            model=model,
            response_schema=response_schema,
        )

    raise RuntimeError(f"Unsupported LLM provider: {normalized_provider}")

