"""
invalid_value_handler.py

Responsible for normalizing placeholder "invalid" values (e.g. "N/A",
"unknown", "-999") into real NaNs, so downstream stages see the true
missing-value rate.

Responsibilities
----------------
✔ Replace known invalid string tokens with NaN.
✔ Replace known invalid numeric sentinels with NaN.

This module DOES NOT
--------------------
✘ Impute or drop missing values (that is the Missing Value Handler's job).
✘ Detect duplicates or identifier columns.
✘ Coerce datatypes.
"""

import pandas as pd

from agents.preprocessing.constants import (
    INVALID_NUMERIC_SENTINELS,
    INVALID_VALUE_TOKENS,
)
from agents.preprocessing.exceptions import InvalidValueHandlingError
from agents.preprocessing.schemas import InvalidValueHandlingResult

# Normalized once at import time: lowercased + stripped, so "N/A", " n/a ",
# and "n/a" all match the same token regardless of casing/whitespace.
_NORMALIZED_INVALID_TOKENS = {token.strip().lower() for token in INVALID_VALUE_TOKENS}


class InvalidValueHandler:
    """
    Normalizes placeholder invalid values to NaN.
    """

    def handle(
        self, dataframe: pd.DataFrame
    ) -> tuple[pd.DataFrame, InvalidValueHandlingResult]:
        """
        Replace invalid placeholder values with NaN.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.

        Returns
        -------
        tuple[pd.DataFrame, InvalidValueHandlingResult]
            The cleaned dataframe and a structured report of what changed.

        Raises
        ------
        InvalidValueHandlingError
            If invalid values cannot be normalized.
        """

        try:
            cleaned = dataframe.copy()

            columns_affected: list[str] = []
            values_replaced = 0

            for column in cleaned.columns:
                series = cleaned[column]

                mask = self._get_invalid_mask(series)

                replaced_count = int(mask.sum())

                if replaced_count > 0:
                    cleaned.loc[mask, column] = pd.NA
                    columns_affected.append(column)
                    values_replaced += replaced_count

            result = InvalidValueHandlingResult(
                columns_affected=columns_affected,
                values_replaced=values_replaced,
            )

            return cleaned, result

        except Exception as exc:
            raise InvalidValueHandlingError(
                "Failed to normalize invalid values."
            ) from exc

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _get_invalid_mask(self, series: pd.Series) -> pd.Series:
        """
        Build a boolean mask flagging cells that hold a placeholder
        "invalid" value, for either string-like or numeric columns.
        """

        if pd.api.types.is_numeric_dtype(series):
            return series.isin(INVALID_NUMERIC_SENTINELS)

        # Object/string columns: compare normalized (lowercased, stripped)
        # string representations against the known invalid tokens. Already
        # missing values (NaN) are excluded since there is nothing to
        # replace there.
        normalized = series.astype("string").str.strip().str.lower()

        return normalized.isin(_NORMALIZED_INVALID_TOKENS) & series.notna()
