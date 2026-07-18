"""
pipeline.py

Connects the Discovery Agent and Preprocessing Agent into a single
end-to-end workflow.

Responsibilities
----------------
✔ Run the Discovery Agent to load + analyze a dataset.
✔ Hand the loaded dataframe straight to the Preprocessing Agent, so the
  file is only ever read from disk once.
✔ Thread the same `target_column` through both agents so the target is
  never dropped, imputed away, or otherwise altered by cleaning.
✔ Assemble a single combined result containing every agent's output.

This module DOES NOT
--------------------
✘ Implement any discovery or cleaning logic itself (that lives in
  agents/discovery/* and agents/preprocessing/*).
✘ Require LangGraph. This is a plain orchestrator; agents/discovery/state.py
  and agents/preprocessing/state.py already define LangGraph-compatible
  state schemas for the day this gets wired into a StateGraph instead.
"""

import pandas as pd

from agents.discovery.agent import DiscoveryAgent
from agents.preprocessing.agent import PreprocessingAgent
from agents.preprocessing.config import PreprocessingConfig
from agents.preprocessing.schemas import PreprocessingResult


class DataSciencePipeline:
    """
    End-to-end pipeline: Discovery Agent -> Preprocessing Agent.
    """

    def __init__(self) -> None:
        self.discovery_agent = DiscoveryAgent()
        self.preprocessing_agent = PreprocessingAgent()

    def run(
        self,
        file_path: str,
        target_column: str | None = None,
        is_time_series: bool = False,
        preprocessing_config: PreprocessingConfig | None = None,
    ) -> dict:
        """
        Run the full discovery -> preprocessing workflow.

        Parameters
        ----------
        file_path : str
            Path to the raw dataset.
        target_column : str | None
            Column the user wants to predict. Passed to both agents so
            the Discovery Agent can detect the ML task and the
            Preprocessing Agent knows never to drop/impute over it.
        is_time_series : bool
            Explicit time-series flag, passed straight through to the
            Discovery Agent's MLTaskDetector.
        preprocessing_config : PreprocessingConfig | None
            Optional override for the Preprocessing Agent's run
            configuration (stage order, thresholds, protected columns,
            etc). Defaults to PreprocessingConfig().

        Returns
        -------
        dict
            {
                "schema": SchemaAnalysisResult,
                "profile": DataProfilingResult,
                "ml_task": MLTaskInfo,
                "preprocessing": PreprocessingResult,
                "cleaned_dataframe": pd.DataFrame,
            }
        """

        # ----------------------------------------
        # Discovery stage: load + analyze the raw dataset
        # ----------------------------------------
        discovery_result = self.discovery_agent.run(
            file_path=file_path,
            target_column=target_column,
            is_time_series=is_time_series,
        )

        raw_dataframe: pd.DataFrame = discovery_result["dataframe"]

        # ----------------------------------------
        # Preprocessing stage: clean the dataframe Discovery already loaded
        # ----------------------------------------
        cleaned_dataframe, preprocessing_result = self.preprocessing_agent.run(
            raw_dataframe,
            target_column=target_column,
            config=preprocessing_config,
            discovery_profile=discovery_result["profile"],
        )

        return {
            "schema": discovery_result["schema"],
            "profile": discovery_result["profile"],
            "ml_task": discovery_result["ml_task"],
            "preprocessing": preprocessing_result,
            "cleaned_dataframe": cleaned_dataframe,
        }
