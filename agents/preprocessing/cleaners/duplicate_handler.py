"""
duplicate_handler.py

Responsible for removing exact duplicate rows and exact duplicate columns.

Responsibilities
----------------
✔ Detect and drop exact duplicate rows.
✔ Detect and drop exact duplicate columns.

This module DOES NOT
--------------------
✘ Detect near-duplicates / fuzzy matches.
✘ Detect identifier columns.
✘ Handle missing or invalid values.
✘ Coerce datatypes.
"""

import pandas as pd

from agents.preprocessing.constants import DUPLICATE_ROW_KEEP_STRATEGY
from agents.preprocessing.exceptions import DuplicateHandlingError
from agents.preprocessing.schemas import DuplicateHandlingResult


class DuplicateHandler:
    """
    Removes exact duplicate rows and columns from a dataset.
    """

    def handle(self, dataframe: pd.DataFrame) -> tuple[pd.DataFrame, DuplicateHandlingResult]:
        """
        Remove duplicate rows and duplicate columns.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.

        Returns
        -------
        tuple[pd.DataFrame, DuplicateHandlingResult]
            The cleaned dataframe and a structured report of what changed.

        Raises
        ------
        DuplicateHandlingError
            If duplicates cannot be removed.
        """

        try:
            rows_before = dataframe.shape[0]

            # ---------------------------------------------------------
            # Drop duplicate columns first. Two columns are duplicates
            # if every value matches; comparing on the transposed frame
            # lets us reuse DataFrame.duplicated() column-wise.
            # ---------------------------------------------------------
            duplicate_columns_removed = self._get_duplicate_columns(dataframe)

            cleaned = dataframe.drop(columns=duplicate_columns_removed)

            # ---------------------------------------------------------
            # Drop duplicate rows.
            # ---------------------------------------------------------
            cleaned = cleaned.drop_duplicates(
                keep=DUPLICATE_ROW_KEEP_STRATEGY
            ).reset_index(drop=True)

            rows_after = cleaned.shape[0]
            duplicate_rows_removed = rows_before - rows_after

            result = DuplicateHandlingResult(
                rows_before=rows_before,
                rows_after=rows_after,
                duplicate_rows_removed=duplicate_rows_removed,
                duplicate_columns_removed=duplicate_columns_removed,
            )

            return cleaned, result

        except Exception as exc:
            raise DuplicateHandlingError(
                "Failed to remove duplicate rows/columns."
            ) from exc

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _get_duplicate_columns(self, dataframe: pd.DataFrame) -> list[str]:
        """
        Identify columns that are exact duplicates of an earlier column.

        The first occurrence of each unique column is kept; later
        duplicates are flagged for removal.
        """

        duplicate_columns: list[str] = []
        seen_columns: list[str] = []

        transposed = dataframe.T

        for column in dataframe.columns:
            column_values = transposed.loc[column]

            is_duplicate = False
            for seen in seen_columns:
                if column_values.equals(transposed.loc[seen]):
                    is_duplicate = True
                    break

            if is_duplicate:
                duplicate_columns.append(column)
            else:
                seen_columns.append(column)

        return duplicate_columns
