"""
summarizer.py

Bridges a structured PreprocessingResult to an LLM provider using the
prompt templates in agents/preprocessing/prompts.py.

The provider only ever sees the serialized JSON report — never the raw
or cleaned dataframe — matching the isolation pattern used by the
Discovery Agent's own optional LLM layer.
"""

from agents.llm.base import LLMProvider
from agents.preprocessing.prompts import (
    PREPROCESSING_SUMMARY_SYSTEM_PROMPT,
    build_preprocessing_summary_prompt,
)
from agents.preprocessing.schemas import PreprocessingResult


class PreprocessingSummarizer:
    """
    Produces a plain-language summary of a PreprocessingResult.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def summarize(self, result: PreprocessingResult) -> str:
        """
        Summarize a PreprocessingResult.

        Parameters
        ----------
        result : PreprocessingResult
            The structured output of the preprocessing pipeline.

        Returns
        -------
        str
            A plain-language summary of the cleaning steps applied.

        Raises
        ------
        LLMConnectionError
            If the provider can't be reached.
        LLMResponseError
            If the provider responds but no usable text can be extracted.
        """

        report_json = result.model_dump_json(indent=2)

        user_prompt = build_preprocessing_summary_prompt(report_json)

        return self.provider.generate(
            system_prompt=PREPROCESSING_SUMMARY_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
