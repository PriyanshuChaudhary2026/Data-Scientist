"""
missing_value_handler.py

Responsible for handling missing values: dropping columns/rows that are
too sparse to be useful, and imputing the rest.

Responsibilities
----------------
✔ Drop columns whose missing percentage exceeds the configured threshold.
✔ Drop rows whose missing percentage exceeds the configured threshold.
✔ Impute remaining numeric columns with the median.
✔ Impute remaining categorical columns with the mode (falling back to a
  constant "missing" label if no mode exists, e.g. an all-null column that
  survived because it belongs to a protected column).

This module DOES NOT
--------------------
✘ Normalize invalid placeholder tokens (that is the Invalid Value
  Handler's job, and must run before this one).
✘ Detect duplicates or identifier columns.
✘ Coerce datatypes.
"""

import pandas as pd

from agents.preprocessing.constants import (
    CATEGORICAL_IMPUTATION_FALLBACK,
    CATEGORICAL_IMPUTATION_STRATEGY,
    MISSING_VALUE_DROP_COLUMN_THRESHOLD,
    MISSING_VALUE_DROP_ROW_THRESHOLD,
    NUMERIC_IMPUTATION_STRATEGY,
)
from agents.preprocessing.exceptions import MissingValueHandlingError
from agents.preprocessing.schemas import (
    ColumnImputationInfo,
    MissingValueHandlingResult,
)


class MissingValueHandler:
    """
    Handles missing values via column/row dropping and imputation.
    """

    def handle(
        self,
        dataframe: pd.DataFrame,
        protected_columns: list[str] | None = None,
        drop_column_threshold: float = MISSING_VALUE_DROP_COLUMN_THRESHOLD,
        drop_row_threshold: float = MISSING_VALUE_DROP_ROW_THRESHOLD,
    ) -> tuple[pd.DataFrame, MissingValueHandlingResult]:
        """
        Handle missing values across the dataset.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.
        protected_columns : list[str] | None
            Columns that must never be dropped (e.g. the target column),
            even if they exceed the missing-value threshold. Protected
            columns are still imputed if they contain missing values.
        drop_column_threshold : float
            Column-level missing percentage above which a column is
            dropped instead of imputed.
        drop_row_threshold : float
            Row-level missing percentage above which a row is dropped
            instead of imputed.

        Returns
        -------
        tuple[pd.DataFrame, MissingValueHandlingResult]
            The cleaned dataframe and a structured report of what changed.

        Raises
        ------
        MissingValueHandlingError
            If missing values cannot be handled.
        """

        try:
            protected = set(protected_columns or [])

            rows_before = dataframe.shape[0]
            cleaned = dataframe.copy()

            # ---------------------------------------------------------
            # Drop columns that are too sparse to impute reliably.
            # ---------------------------------------------------------
            columns_dropped = self._get_columns_to_drop(
                cleaned, protected, drop_column_threshold
            )
            cleaned = cleaned.drop(columns=columns_dropped)

            # ---------------------------------------------------------
            # Drop rows that are too sparse across the remaining columns.
            # ---------------------------------------------------------
            row_missing_fraction = cleaned.isna().sum(axis=1) / max(
                cleaned.shape[1], 1
            )
            rows_to_keep = row_missing_fraction <= drop_row_threshold
            cleaned = cleaned.loc[rows_to_keep].reset_index(drop=True)

            rows_after = cleaned.shape[0]
            rows_dropped = rows_before - rows_after

            # ---------------------------------------------------------
            # Impute remaining missing values.
            # ---------------------------------------------------------
            imputations = self._impute(cleaned)

            result = MissingValueHandlingResult(
                rows_before=rows_before,
                rows_after=rows_after,
                rows_dropped=rows_dropped,
                columns_dropped=columns_dropped,
                imputations=imputations,
            )

            return cleaned, result

        except Exception as exc:
            raise MissingValueHandlingError(
                "Failed to handle missing values."
            ) from exc

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _get_columns_to_drop(
        self,
        dataframe: pd.DataFrame,
        protected: set[str],
        drop_column_threshold: float,
    ) -> list[str]:
        """
        Identify columns whose missing percentage exceeds the threshold,
        excluding protected columns.
        """

        row_count = dataframe.shape[0]

        if row_count == 0:
            return []

        columns_to_drop: list[str] = []

        for column in dataframe.columns:
            if column in protected:
                continue

            missing_fraction = dataframe[column].isna().sum() / row_count

            if missing_fraction > drop_column_threshold:
                columns_to_drop.append(column)

        return columns_to_drop

    def _impute(self, dataframe: pd.DataFrame) -> list[ColumnImputationInfo]:
        """
        Impute missing values in-place (on the given dataframe) and
        return a structured report of what was done per column.
        """

        imputations: list[ColumnImputationInfo] = []

        for column in dataframe.columns:
            missing_count = int(dataframe[column].isna().sum())

            if missing_count == 0:
                continue

            series = dataframe[column]

            if pd.api.types.is_numeric_dtype(series):
                fill_value = series.median()
                strategy = NUMERIC_IMPUTATION_STRATEGY

            else:
                mode_values = series.mode(dropna=True)

                if len(mode_values) > 0:
                    fill_value = mode_values.iloc[0]
                    strategy = CATEGORICAL_IMPUTATION_STRATEGY
                else:
                    fill_value = CATEGORICAL_IMPUTATION_FALLBACK
                    strategy = "constant"

            dataframe[column] = series.fillna(fill_value)

            imputations.append(
                ColumnImputationInfo(
                    column=column,
                    strategy=strategy,
                    missing_count=missing_count,
                    fill_value=str(fill_value),
                )
            )

        return imputations
