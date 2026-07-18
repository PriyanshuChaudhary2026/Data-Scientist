"""
ollama_provider.py

LLM provider backed by a local Ollama server running the `mistral` model.

Uses Ollama's `/api/chat` endpoint over plain HTTP (no SDK), the same
"direct HTTP" pattern used by the Discovery Agent's Mistral integration,
so switching between a hosted Mistral API and a local Ollama Mistral
model is just a different provider behind the same interface.
"""

import requests

from agents.llm.base import LLMProvider
from agents.llm.exceptions import LLMConnectionError, LLMResponseError

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

DEFAULT_OLLAMA_MODEL = "mistral"

DEFAULT_TIMEOUT_SECONDS = 60


class OllamaMistralProvider(LLMProvider):
    """
    Calls a locally running Ollama server serving the `mistral` model.

    Requires Ollama to be installed and running locally with the model
    pulled, e.g.:

        ollama pull mistral
        ollama serve
    """

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Generate a text completion via Ollama's chat endpoint.

        Parameters
        ----------
        system_prompt : str
            Instructions describing the assistant's role/behavior.
        user_prompt : str
            The actual request text.

        Returns
        -------
        str
            The model's text response, stripped of leading/trailing
            whitespace.

        Raises
        ------
        LLMConnectionError
            If the local Ollama server can't be reached (e.g. it isn't
            running).
        LLMResponseError
            If Ollama responds but no usable text can be extracted.
        """

        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }

        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()

        except requests.exceptions.RequestException as exc:
            raise LLMConnectionError(
                f"Could not reach Ollama at '{self.base_url}'. "
                f"Is `ollama serve` running with the '{self.model}' model "
                f"pulled? (ollama pull {self.model})"
            ) from exc

        try:
            data = response.json()
            content = data["message"]["content"]

        except (ValueError, KeyError, TypeError) as exc:
            raise LLMResponseError(
                "Ollama responded, but no usable text could be extracted "
                "from the response."
            ) from exc

        return content.strip()
