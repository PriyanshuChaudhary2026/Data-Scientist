"""
identifier_handler.py

Responsible for dropping identifier-like columns (e.g. CustomerID, UUID)
that carry no predictive signal.

Responsibilities
----------------
✔ Reuse identifier columns already detected by the Discovery Agent's
  DataProfiler, when that report is available, instead of recomputing
  detection from scratch.
✔ Fall back to its own name-based heuristic when no Discovery report is
  supplied (e.g. when the Preprocessing Agent is run standalone).
✔ Drop identifier columns, except any explicitly protected column.

This module DOES NOT
--------------------
✘ Perform cardinality-based identifier detection itself when a Discovery
  report is available — that would repeat work the Discovery Agent's
  DataProfiler already did.
✘ Handle duplicates, invalid values, missing values, or dtypes.
"""

import re

import pandas as pd

from agents.preprocessing.constants import IDENTIFIER_KEYWORDS
from agents.preprocessing.exceptions import IdentifierHandlingError
from agents.preprocessing.schemas import IdentifierHandlingResult

# Normalized once at import time so that "CustomerID", "customer_id", and
# "Customer-Id" all match "customerid" regardless of casing/separators.
_NORMALIZED_IDENTIFIER_KEYWORDS = {
    re.sub(r"[^a-z0-9]", "", keyword.lower()) for keyword in IDENTIFIER_KEYWORDS
}


class IdentifierHandler:
    """
    Drops identifier-like columns from a dataset.
    """

    def handle(
        self,
        dataframe: pd.DataFrame,
        protected_columns: list[str] | None = None,
        known_identifier_columns: list[str] | None = None,
    ) -> tuple[pd.DataFrame, IdentifierHandlingResult]:
        """
        Drop identifier-like columns.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.
        protected_columns : list[str] | None
            Columns that must never be dropped (e.g. the target column),
            even if they match an identifier keyword.
        known_identifier_columns : list[str] | None
            Identifier columns already detected by the Discovery Agent's
            DataProfiler (name heuristics + cardinality). When provided,
            these are used directly instead of re-running name-based
            detection here, so the two agents never disagree and the
            dataset isn't scanned twice for the same thing. When None
            (e.g. Preprocessing Agent run standalone, without a Discovery
            report), falls back to this handler's own name heuristic.

        Returns
        -------
        tuple[pd.DataFrame, IdentifierHandlingResult]
            The cleaned dataframe and a structured report of what changed.

        Raises
        ------
        IdentifierHandlingError
            If identifier columns cannot be handled.
        """

        try:
            protected = set(protected_columns or [])

            if known_identifier_columns is not None:
                identifier_columns = [
                    column
                    for column in known_identifier_columns
                    if column in dataframe.columns and column not in protected
                ]
            else:
                identifier_columns = [
                    column
                    for column in dataframe.columns
                    if column not in protected and self._is_identifier_column(column)
                ]

            cleaned = dataframe.drop(columns=identifier_columns)

            result = IdentifierHandlingResult(
                identifier_columns_removed=identifier_columns
            )

            return cleaned, result

        except Exception as exc:
            raise IdentifierHandlingError(
                "Failed to remove identifier columns."
            ) from exc

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _is_identifier_column(self, column: str) -> bool:
        """
        Check whether a column name matches an identifier keyword after
        normalization (lowercased, non-alphanumeric characters stripped).
        """

        normalized = re.sub(r"[^a-z0-9]", "", str(column).lower())

        return normalized in _NORMALIZED_IDENTIFIER_KEYWORDS
