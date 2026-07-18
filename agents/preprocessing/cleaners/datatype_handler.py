"""
datatype_handler.py

Responsible for coercing object (string) columns into more precise dtypes
(numeric or boolean) once values are clean and complete.

Responsibilities
----------------
✔ Coerce object columns that are "numeric-like" into numeric dtypes.
✔ Coerce object columns that are "boolean-like" into boolean dtype.
✔ Skip columns the Discovery Agent's DataProfiler already flagged as
  high-cardinality / free-text, since those were already identified as
  not being numeric or boolean and probing them again wastes a full
  column scan for a result Discovery already produced.

This module DOES NOT
--------------------
✘ Handle missing or invalid values (must run before this handler).
✘ Parse or expand datetime columns (that is the Datetime Handler's job,
  and deliberately runs after this one so it operates on final values).
✘ Detect duplicates or identifier columns.
"""

import pandas as pd

from agents.preprocessing.constants import (
    BOOLEAN_COERCION_SUCCESS_THRESHOLD,
    BOOLEAN_FALSE_VALUES,
    BOOLEAN_TRUE_VALUES,
    NUMERIC_COERCION_SUCCESS_THRESHOLD,
)
from agents.preprocessing.exceptions import DatatypeHandlingError
from agents.preprocessing.schemas import ColumnConversionInfo, DatatypeHandlingResult

_BOOLEAN_VALUE_MAP = {value: True for value in BOOLEAN_TRUE_VALUES}
_BOOLEAN_VALUE_MAP.update({value: False for value in BOOLEAN_FALSE_VALUES})


class DatatypeHandler:
    """
    Coerces object columns into numeric or boolean dtypes where possible.
    """

    def handle(
        self,
        dataframe: pd.DataFrame,
        skip_columns: list[str] | None = None,
    ) -> tuple[pd.DataFrame, DatatypeHandlingResult]:
        """
        Coerce column datatypes.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.
        skip_columns : list[str] | None
            Columns to leave untouched, typically high-cardinality /
            free-text columns already identified by the Discovery
            Agent's DataProfiler. Skipping them here avoids a pointless
            numeric/boolean coercion attempt on columns already known
            not to be numeric or boolean.

        Returns
        -------
        tuple[pd.DataFrame, DatatypeHandlingResult]
            The cleaned dataframe and a structured report of what changed.

        Raises
        ------
        DatatypeHandlingError
            If datatypes cannot be coerced.
        """

        try:
            cleaned = dataframe.copy()
            skip = set(skip_columns or [])

            conversions: list[ColumnConversionInfo] = []

            for column in cleaned.columns:
                if column in skip:
                    continue

                series = cleaned[column]

                if series.dtype != object and str(series.dtype) != "string":
                    continue

                original_dtype = str(series.dtype)

                # ---------------------------------------------------------
                # Try boolean coercion first: a column of "Yes"/"No" would
                # also parse as numeric-fail, but should be a bool, not
                # left as an object column.
                # ---------------------------------------------------------
                boolean_series = self._try_boolean_coercion(series)

                if boolean_series is not None:
                    cleaned[column] = boolean_series
                    conversions.append(
                        ColumnConversionInfo(
                            column=column,
                            original_dtype=original_dtype,
                            converted_dtype=str(boolean_series.dtype),
                        )
                    )
                    continue

                # ---------------------------------------------------------
                # Try numeric coercion next.
                # ---------------------------------------------------------
                numeric_series = self._try_numeric_coercion(series)

                if numeric_series is not None:
                    cleaned[column] = numeric_series
                    conversions.append(
                        ColumnConversionInfo(
                            column=column,
                            original_dtype=original_dtype,
                            converted_dtype=str(numeric_series.dtype),
                        )
                    )

            result = DatatypeHandlingResult(conversions=conversions)

            return cleaned, result

        except Exception as exc:
            raise DatatypeHandlingError(
                "Failed to coerce column datatypes."
            ) from exc

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _try_numeric_coercion(self, series: pd.Series) -> pd.Series | None:
        """
        Attempt to convert an object column to numeric. Returns the
        converted series if enough non-null values parse successfully,
        otherwise returns None and leaves the column untouched.
        """

        non_null = series.dropna()

        if len(non_null) == 0:
            return None

        coerced = pd.to_numeric(non_null, errors="coerce")

        success_rate = coerced.notna().sum() / len(non_null)

        if success_rate < NUMERIC_COERCION_SUCCESS_THRESHOLD:
            return None

        return pd.to_numeric(series, errors="coerce")

    def _try_boolean_coercion(self, series: pd.Series) -> pd.Series | None:
        """
        Attempt to convert an object column to boolean. Returns the
        converted series if enough non-null values match a known
        boolean token, otherwise returns None and leaves the column
        untouched.
        """

        non_null = series.dropna()

        if len(non_null) == 0:
            return None

        normalized = non_null.astype(str).str.strip().str.lower()

        matches = normalized.isin(_BOOLEAN_VALUE_MAP.keys())

        success_rate = matches.sum() / len(non_null)

        if success_rate < BOOLEAN_COERCION_SUCCESS_THRESHOLD:
            return None

        full_normalized = series.astype(str).str.strip().str.lower()

        return full_normalized.map(_BOOLEAN_VALUE_MAP)
