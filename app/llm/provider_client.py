"""
Multi-provider LLM adapter for MedExtract-IA correction, classification & translation.

Supports Google Gemini, Anthropic Claude, OpenAI, Groq, Mistral AI, and OpenRouter
while keeping Gemini responseSchema inputs and JSON output shapes uniform for callers.
"""

from __future__ import annotations

import json
import os
import re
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


def _call_anthropic(
    system_prompt: str,
    contents: List[Dict[str, Any]],
    *,
    api_key: str,
    model: Optional[str] = None,
    response_schema: Optional[Dict[str, Any]] = None,
) -> str:
    import anthropic

    key = (api_key or os.getenv("ANTHROPIC_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY not configured")
    resolved_model = (model or "claude-3-5-sonnet-20241022").strip()
    client = anthropic.Anthropic(api_key=key)
    messages = contents_to_messages(contents)

    # Older Claude 3 models cap at 4096 output tokens; 3.5+ accept 8192+.
    max_tokens = 4096 if re.search(r"claude-3-(opus|sonnet|haiku)-20240[23]", resolved_model) else 8192

    kwargs: Dict[str, Any] = {
        "model": resolved_model,
        "max_tokens": max_tokens,
        "messages": messages,
        "temperature": 0.2,
    }
    if system_prompt:
        kwargs["system"] = system_prompt

    wrapped = False
    if response_schema is not None:
        tool_schema, wrapped = _wrap_schema_if_array(response_schema)
        kwargs["tools"] = [
            {
                "name": "emit_structured_output",
                "description": "Return the structured JSON result strictly matching the schema.",
                "input_schema": tool_schema,
            }
        ]
        kwargs["tool_choice"] = {"type": "tool", "name": "emit_structured_output"}

    try:
        resp = client.messages.create(**kwargs)
    except Exception as exc:
        # Retry once with 4096 if model rejects 8192 max_tokens
        if max_tokens > 4096 and "max_tokens" in str(exc).lower():
            kwargs["max_tokens"] = 4096
            resp = client.messages.create(**kwargs)
        else:
            raise

    if response_schema is not None:
        for block in getattr(resp, "content", []) or []:
            if getattr(block, "type", None) == "tool_use":
                payload = getattr(block, "input", {})
                if wrapped and isinstance(payload, dict) and "items" in payload:
                    return json.dumps(payload["items"], ensure_ascii=False)
                return json.dumps(payload, ensure_ascii=False)

    parts: List[str] = []
    for block in getattr(resp, "content", []) or []:
        if getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", ""))
    raw = "".join(parts)
    return _unwrap_json_payload(raw, wrapped)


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

