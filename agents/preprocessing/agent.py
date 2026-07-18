from typing import Any

import pandas as pd

from agents.preprocessing.config import PreprocessingConfig
from agents.preprocessing.preprocess_pipeline import PreprocessingPipeline
from agents.preprocessing.schemas import PreprocessingResult


class PreprocessingAgent:
    """
    Preprocessing Agent

    Thin entry point that orchestrates the complete preprocessing
    workflow. Mirrors the Discovery Agent's structure: this class holds
    no cleaning logic itself, it only wires the pipeline together.
    """

    def __init__(self) -> None:
        self.pipeline = PreprocessingPipeline()

    def run(
        self,
        dataframe: pd.DataFrame,
        target_column: str | None = None,
        config: PreprocessingConfig | None = None,
        discovery_profile: Any = None,
    ) -> tuple[pd.DataFrame, PreprocessingResult]:

        # ----------------------------------------
        # Run preprocessing pipeline
        # ----------------------------------------
        cleaned_dataframe, result = self.pipeline.run(
            dataframe,
            target_column=target_column,
            config=config,
            discovery_profile=discovery_profile,
        )

        return cleaned_dataframe, result
