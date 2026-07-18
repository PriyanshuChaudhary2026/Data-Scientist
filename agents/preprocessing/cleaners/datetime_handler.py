"""
datetime_handler.py

Responsible for parsing datetime-like columns and deriving calendar
features from them. Runs last in the pipeline so feature derivation
happens on final, cleaned column values.

Responsibilities
----------------
✔ Reuse datetime columns already detected by the Discovery Agent's
  DataProfiler, when that report is available, parsing them directly
  instead of re-running sample-based detection.
✔ Fall back to its own sample-parsing heuristic for any remaining object
  columns not covered by the Discovery report (or when no report is
  supplied at all).
✔ Parse detected columns to pandas datetime dtype.
✔ Derive calendar features (year, month, day, day_of_week, is_weekend).

This module DOES NOT
--------------------
✘ Decide whether a dataset "is time series" (that is an explicit,
  user-provided flag used by the Discovery Agent's MLTaskDetector, not
  something inferred from the presence of a datetime column here).
✘ Handle missing/invalid values or coerce non-datetime dtypes.
✘ Detect duplicates or identifier columns.
"""

import pandas as pd

from agents.preprocessing.constants import (
    DATETIME_DERIVED_FEATURES,
    DATETIME_PARSE_SAMPLE_SIZE,
    DATETIME_PARSE_SUCCESS_THRESHOLD,
)
from agents.preprocessing.exceptions import DatetimeHandlingError
from agents.preprocessing.schemas import DatetimeHandlingResult


class DatetimeHandler:
    """
    Parses datetime columns and derives calendar features from them.
    """

    def handle(
        self,
        dataframe: pd.DataFrame,
        known_datetime_columns: list[str] | None = None,
    ) -> tuple[pd.DataFrame, DatetimeHandlingResult]:
        """
        Parse datetime columns and derive calendar features.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.
        known_datetime_columns : list[str] | None
            Datetime columns already detected by the Discovery Agent's
            DataProfiler. When provided, these columns are parsed
            directly, skipping the sample-based detection heuristic.
            Any other columns are still checked with the heuristic, in
            case earlier cleaning stages (e.g. invalid value
            normalization) revealed a datetime column Discovery couldn't
            see. When None, every column is checked with the heuristic.

        Returns
        -------
        tuple[pd.DataFrame, DatetimeHandlingResult]
            The cleaned dataframe (with derived feature columns appended)
            and a structured report of what changed.

        Raises
        ------
        DatetimeHandlingError
            If datetime columns cannot be parsed or expanded.
        """

        try:
            cleaned = dataframe.copy()
            known = set(known_datetime_columns or [])

            datetime_columns_parsed: list[str] = []
            derived_features_added: list[str] = []

            for column in dataframe.columns:
                series = cleaned[column]

                if pd.api.types.is_datetime64_any_dtype(series):
                    parsed = series
                elif column in known:
                    parsed = pd.to_datetime(series, errors="coerce")
                elif self._looks_like_datetime(series):
                    parsed = pd.to_datetime(series, errors="coerce")
                else:
                    continue

                cleaned[column] = parsed
                datetime_columns_parsed.append(column)

                new_columns = self._derive_features(cleaned, column, parsed)
                derived_features_added.extend(new_columns)

            result = DatetimeHandlingResult(
                datetime_columns_parsed=datetime_columns_parsed,
                derived_features_added=derived_features_added,
            )

            return cleaned, result

        except Exception as exc:
            raise DatetimeHandlingError(
                "Failed to parse/expand datetime columns."
            ) from exc

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _looks_like_datetime(self, series: pd.Series) -> bool:
        """
        Sample a column and check whether enough non-null values parse
        successfully as datetimes to treat the whole column as datetime.
        """

        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            return False

        non_null = series.dropna()

        if len(non_null) == 0:
            return False

        sample = non_null.sample(
            n=min(DATETIME_PARSE_SAMPLE_SIZE, len(non_null)),
            random_state=0,
        )

        parsed = pd.to_datetime(sample, errors="coerce")

        success_rate = parsed.notna().sum() / len(sample)

        return success_rate >= DATETIME_PARSE_SUCCESS_THRESHOLD

    def _derive_features(
        self,
        dataframe: pd.DataFrame,
        column: str,
        parsed: pd.Series,
    ) -> list[str]:
        """
        Add year/month/day/day_of_week/is_weekend feature columns derived
        from a parsed datetime column, prefixed with the source column
        name so features from multiple datetime columns don't collide.
        """

        added: list[str] = []

        for feature in DATETIME_DERIVED_FEATURES:
            feature_column = f"{column}_{feature}"

            if feature == "year":
                dataframe[feature_column] = parsed.dt.year
            elif feature == "month":
                dataframe[feature_column] = parsed.dt.month
            elif feature == "day":
                dataframe[feature_column] = parsed.dt.day
            elif feature == "day_of_week":
                dataframe[feature_column] = parsed.dt.dayofweek
            elif feature == "is_weekend":
                dataframe[feature_column] = parsed.dt.dayofweek >= 5
            else:
                continue

            added.append(feature_column)

        return added
