"""
exceptions.py

Custom exceptions for the LLM provider layer.
"""


class LLMProviderError(Exception):
    """Base exception for all LLM provider errors."""


class LLMConnectionError(LLMProviderError):
    """Raised when the LLM provider (e.g. a local Ollama server) can't be
    reached. Callers should treat this as a soft failure — the LLM layer
    is always optional; a summary that can't be generated should never
    take down the deterministic pipeline."""


class LLMResponseError(LLMProviderError):
    """Raised when the LLM provider responds but the response can't be
    parsed into usable text."""
