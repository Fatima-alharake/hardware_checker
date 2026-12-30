"""Shared Gemini LLM factory and response helpers."""

from __future__ import annotations

from typing import Any

from src.config import AppConfig


def build_gemini_llm(config: AppConfig) -> Any:
    """Instantiate the Gemini chat model from AppConfig."""
    if not config.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required for LLM-powered extraction and chat.")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=config.gemini_model,
        google_api_key=config.gemini_api_key,
        temperature=0,
    )


def extract_text(content: Any) -> str:
    """Normalize LangChain/Gemini message content (str or content-block list) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()
