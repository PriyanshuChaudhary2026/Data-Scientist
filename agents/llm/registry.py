"""
registry.py

Registry-based provider factory for the LLM layer, mirroring the same
provider-factory pattern used elsewhere in this project. Adding a new
provider means adding one entry here — callers never construct a
provider class directly.
"""

from typing import Any, Callable

from agents.llm.base import LLMProvider
from agents.llm.ollama_provider import OllamaMistralProvider

_PROVIDER_REGISTRY: dict[str, Callable[..., LLMProvider]] = {
    "ollama_mistral": OllamaMistralProvider,
}


def get_llm_provider(name: str, **kwargs: Any) -> LLMProvider:
    """
    Construct an LLM provider by name.

    Parameters
    ----------
    name : str
        Registered provider name. Currently supported: "ollama_mistral".
    **kwargs
        Forwarded to the provider's constructor (e.g. `base_url`,
        `model`, `timeout` for OllamaMistralProvider).

    Returns
    -------
    LLMProvider

    Raises
    ------
    ValueError
        If `name` isn't a registered provider.
    """

    provider_class = _PROVIDER_REGISTRY.get(name)

    if provider_class is None:
        available = ", ".join(sorted(_PROVIDER_REGISTRY))
        raise ValueError(
            f"Unknown LLM provider '{name}'. Available providers: {available}"
        )

    return provider_class(**kwargs)
