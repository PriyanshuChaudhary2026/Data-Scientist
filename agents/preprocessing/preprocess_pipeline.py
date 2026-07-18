"""
preprocess_pipeline.py

Orchestrates the deterministic cleaning stages in the deliberate order
documented in constants.PIPELINE_STAGE_ORDER.

Responsibilities
----------------
✔ Run each cleaner in the correct order.
✔ Thread the target column through as a protected column so no cleaner
  drops or blanks it out.
✔ Thread the Discovery Agent's DataProfilingResult through to the
  cleaners that can use it (identifier / datetime / high-cardinality
  columns), so preprocessing reuses what Discovery already computed
  instead of re-detecting the same things from scratch.
✔ Assemble a single structured PreprocessingResult from each stage's
  individual result.

This module DOES NOT
--------------------
✘ Implement any cleaning logic itself (that lives in agents/preprocessing
  /cleaners/*).
✘ Talk to an LLM.
"""

from typing import Any

import pandas as pd

from agents.preprocessing.cleaners.datatype_handler import DatatypeHandler
from agents.preprocessing.cleaners.datetime_handler import DatetimeHandler
from agents.preprocessing.cleaners.duplicate_handler import DuplicateHandler
from agents.preprocessing.cleaners.identifier_handler import IdentifierHandler
from agents.preprocessing.cleaners.invalid_value_handler import InvalidValueHandler
from agents.preprocessing.cleaners.missing_value_handler import MissingValueHandler
from agents.preprocessing.config import PreprocessingConfig
from agents.preprocessing.exceptions import PreprocessingPipelineError
from agents.preprocessing.schemas import PreprocessingResult


def _get_field(source: Any, field: str) -> list[str]:
    """
    Read a list field off a Discovery DataProfilingResult, whether it was
    passed in as the Pydantic model itself or as a plain dict (e.g. after
    a round-trip through `.model_dump()` / JSON, such as when the report
    arrives via a LangGraph state).
    """

    if source is None:
        return []

    if isinstance(source, dict):
        return list(source.get(field, []) or [])

    return list(getattr(source, field, []) or [])


class PreprocessingPipeline:
    """
    Runs the full set of preprocessing cleaners over a dataset in order.
    """

    def __init__(self) -> None:
        self.duplicate_handler = DuplicateHandler()
        self.identifier_handler = IdentifierHandler()
        self.invalid_value_handler = InvalidValueHandler()
        self.missing_value_handler = MissingValueHandler()
        self.datatype_handler = DatatypeHandler()
        self.datetime_handler = DatetimeHandler()

    def run(
        self,
        dataframe: pd.DataFrame,
        target_column: str | None = None,
        config: PreprocessingConfig | None = None,
        discovery_profile: Any = None,
    ) -> tuple[pd.DataFrame, PreprocessingResult]:
        """
        Run the preprocessing pipeline.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset, typically already loaded and profiled by the
            Discovery Agent.
        target_column : str | None
            Column the user wants to predict. Automatically added to the
            protected columns list so no stage drops or blanks it out.
        config : PreprocessingConfig | None
            Run configuration. Defaults to PreprocessingConfig() (the full
            pipeline, in the documented order).
        discovery_profile : DataProfilingResult | dict | None
            The Discovery Agent's DataProfilingResult (or its serialized
            dict form). When provided, its `identifier_columns`,
            `datetime_columns`, and `high_cardinality_columns` are handed
            to the relevant cleaners so they reuse Discovery's detection
            instead of recomputing it. When None, every cleaner falls
            back to its own from-scratch heuristic.

        Returns
        -------
        tuple[pd.DataFrame, PreprocessingResult]
            The fully cleaned dataframe and a structured report describing
            every stage that ran.

        Raises
        ------
        PreprocessingPipelineError
            If the pipeline fails to complete.
        """

        try:
            config = config or PreprocessingConfig()

            protected_columns = list(config.protected_columns)
            if target_column and target_column not in protected_columns:
                protected_columns.append(target_column)

            known_identifier_columns = _get_field(
                discovery_profile, "identifier_columns"
            )
            known_datetime_columns = _get_field(
                discovery_profile, "datetime_columns"
            )
            known_high_cardinality_columns = _get_field(
                discovery_profile, "high_cardinality_columns"
            )

            rows_before, columns_before = dataframe.shape

            current = dataframe
            stages_applied: list[str] = []

            stage_results: dict[str, object] = {}

            for stage in config.stages:
                if stage == "duplicates":
                    current, stage_results["duplicates"] = (
                        self.duplicate_handler.handle(current)
                    )

                elif stage == "identifiers":
                    identifier_hint = (
                        known_identifier_columns
                        if discovery_profile is not None
                        else None
                    )

                    if config.drop_identifier_columns:
                        current, stage_results["identifiers"] = (
                            self.identifier_handler.handle(
                                current,
                                protected_columns=protected_columns,
                                known_identifier_columns=identifier_hint,
                            )
                        )
                    else:
                        stage_results["identifiers"] = (
                            self.identifier_handler.handle(
                                current,
                                protected_columns=list(current.columns),
                                known_identifier_columns=identifier_hint,
                            )[1]
                        )

                elif stage == "invalid_values":
                    current, stage_results["invalid_values"] = (
                        self.invalid_value_handler.handle(current)
                    )

                elif stage == "missing_values":
                    current, stage_results["missing_values"] = (
                        self.missing_value_handler.handle(
                            current,
                            protected_columns=protected_columns,
                            drop_column_threshold=(
                                config.missing_value_drop_column_threshold
                            ),
                            drop_row_threshold=(
                                config.missing_value_drop_row_threshold
                            ),
                        )
                    )

                elif stage == "datatypes":
                    current, stage_results["datatypes"] = (
                        self.datatype_handler.handle(
                            current,
                            skip_columns=known_high_cardinality_columns or None,
                        )
                    )

                elif stage == "datetime":
                    current, stage_results["datetime"] = (
                        self.datetime_handler.handle(
                            current,
                            known_datetime_columns=(
                                known_datetime_columns
                                if discovery_profile is not None
                                else None
                            ),
                        )
                    )

                else:
                    continue

                stages_applied.append(stage)

            rows_after, columns_after = current.shape

            result = PreprocessingResult(
                rows_before=rows_before,
                columns_before=columns_before,
                rows_after=rows_after,
                columns_after=columns_after,
                duplicates=stage_results["duplicates"],
                identifiers=stage_results["identifiers"],
                invalid_values=stage_results["invalid_values"],
                missing_values=stage_results["missing_values"],
                datatypes=stage_results["datatypes"],
                datetime=stage_results["datetime"],
                stages_applied=stages_applied,
            )

            return current, result

        except Exception as exc:
            raise PreprocessingPipelineError(
                "Failed to complete preprocessing pipeline."
            ) from exc
