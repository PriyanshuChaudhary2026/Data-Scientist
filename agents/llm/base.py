"""
base.py

Abstract base class for LLM providers.

The LLM layer follows the same isolation principle used elsewhere in this
project: providers receive only serialized text (a system prompt + a user
prompt built from JSON reports), never a raw dataframe. This keeps every
provider swappable and keeps the deterministic pipeline fully usable with
no LLM configured at all.
"""

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """
    Common interface every LLM provider must implement.
    """

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Generate a text completion.

        Parameters
        ----------
        system_prompt : str
            Instructions describing the assistant's role/behavior.
        user_prompt : str
            The actual request, typically built from a serialized JSON
            report (e.g. a PreprocessingResult).

        Returns
        -------
        str
            The model's text response.

        Raises
        ------
        LLMConnectionError
            If the provider cannot be reached.
        LLMResponseError
            If the provider responds but no usable text can be extracted.
        """

        raise NotImplementedError
