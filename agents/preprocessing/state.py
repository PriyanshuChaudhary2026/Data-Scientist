"""
state.py

LangGraph-compatible state definition for the Preprocessing Agent node.

Kept as a plain TypedDict (rather than a Pydantic model) so it can be used
directly as a LangGraph StateGraph state schema without adapters.
"""

from typing import Any, TypedDict

import pandas as pd


class PreprocessingState(TypedDict, total=False):
    """
    State passed into and out of the Preprocessing Agent node.

    Fields
    ------
    dataframe : pd.DataFrame
        The dataset to preprocess. Populated upstream, typically by the
        Discovery Agent's DatasetLoader.
    target_column : str | None
        Column the user wants to predict, if any. Passed through untouched
        so downstream nodes retain it after column drops/renames.
    discovery_report : dict | None
        Serialized Discovery Agent output (schema + profile + ml_task),
        used by the cleaners to make informed decisions (e.g. which
        columns were flagged as identifiers) without recomputing them.
    preprocessing_result : dict | None
        Serialized PreprocessingResult once the pipeline has run.
    processed_dataframe : pd.DataFrame | None
        The cleaned dataset, populated once the pipeline has run.
    errors : list[str]
        Accumulated error messages, if any stage fails non-fatally.
    """

    dataframe: pd.DataFrame
    target_column: str | None
    discovery_report: dict[str, Any] | None
    preprocessing_result: dict[str, Any] | None
    processed_dataframe: pd.DataFrame | None
    errors: list[str]
