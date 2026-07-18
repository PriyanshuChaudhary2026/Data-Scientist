"""
data_profiler.py

Responsible for profiling the contents of a dataset.

Responsibilities
----------------
✔ Missing value detection (per column + totals)
✔ Duplicate row detection
✔ Duplicate column detection
✔ Identifier column detection
✔ Datetime-like column detection
✔ High cardinality / free-text column detection
✔ Per-column profiling summary (including numeric and categorical stats)
✔ Pearson correlation matrix across numeric columns

This module DOES NOT
--------------------
✘ Load datasets
✘ Analyze schema (dimensions, dtypes, memory)
✘ Detect ML task type
✘ Modify the dataset
"""

import re
import warnings

import pandas as pd

from agents.discovery.constants import (
    CORRELATION_METHOD,
    DATETIME_PARSE_SAMPLE_SIZE,
    DATETIME_PARSE_SUCCESS_THRESHOLD,
    HIGH_CARDINALITY_THRESHOLD,
    IDENTIFIER_KEYWORDS,
    OUTLIER_IQR_MULTIPLIER,
    STRONG_CORRELATION_THRESHOLD,
    TEXT_UNIQUE_RATIO_THRESHOLD,
    TOP_VALUES_COUNT,
)
from agents.discovery.exceptions import DataProfilingError
from agents.discovery.schemas import (
    ColumnProfile,
    CorrelationMatrixResult,
    CorrelationPair,
    DataProfilingResult,
    DuplicateInfo,
    MissingValueInfo,
)

# Identifier keywords normalized once at import time (strip everything that
# isn't a letter or digit, e.g. "customer_id" -> "customerid"), so column
# names like "CustomerID", "customer-id", or "Customer Id" all match the
# same keyword regardless of casing, spacing, or separators.
_NORMALIZED_IDENTIFIER_KEYWORDS = {
    re.sub(r"[^a-z0-9]", "", keyword.lower()) for keyword in IDENTIFIER_KEYWORDS
}


class DataProfiler:
    """
    Profiles the contents of a dataset.
    """

    def profile(self, dataframe: pd.DataFrame) -> DataProfilingResult:
        """
        Profile a dataset.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.

        Returns
        -------
        DataProfilingResult
            Structured profiling metadata.

        Raises
        ------
        DataProfilingError
            If the dataset cannot be profiled.
        """

        try:
            row_count = dataframe.shape[0]

            missing_values = self._get_missing_values(dataframe, row_count)
            total_missing_cells = sum(m.missing_count for m in missing_values)
            total_cells = dataframe.shape[0] * dataframe.shape[1]
            total_missing_percentage = self._safe_percentage(
                total_missing_cells, total_cells
            )

            duplicates = self._get_duplicate_info(dataframe, row_count)

            identifier_columns = self._get_identifier_columns(dataframe, row_count)
            datetime_columns = self._get_datetime_columns(dataframe)
            high_cardinality_columns = self._get_high_cardinality_columns(
                dataframe, row_count, identifier_columns
            )

            column_profiles = self._get_column_profiles(
                dataframe,
                row_count,
                identifier_columns,
                datetime_columns,
                high_cardinality_columns,
            )

            correlation_matrix = self.get_correlation_matrix(dataframe)

            return DataProfilingResult(
                missing_values=missing_values,
                total_missing_cells=total_missing_cells,
                total_missing_percentage=total_missing_percentage,
                duplicates=duplicates,
                identifier_columns=identifier_columns,
                datetime_columns=datetime_columns,
                high_cardinality_columns=high_cardinality_columns,
                column_profiles=column_profiles,
                correlation_matrix=correlation_matrix,
            )

        except Exception as exc:
            raise DataProfilingError(
                "Failed to profile dataset."
            ) from exc

    def get_correlation_matrix(
        self,
        dataframe: pd.DataFrame,
    ) -> CorrelationMatrixResult:
        """
        Compute the Pearson correlation matrix across all numeric columns.

        Can be called independently of `profile()` if only correlation
        information is needed.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.

        Returns
        -------
        CorrelationMatrixResult
            Correlation matrix plus the strongly correlated column pairs
            (|correlation| >= STRONG_CORRELATION_THRESHOLD).
        """

        numeric_dataframe = dataframe.select_dtypes(include="number")
        columns = numeric_dataframe.columns.tolist()

        if len(columns) < 2:
            return CorrelationMatrixResult(
                columns=columns,
                matrix={},
                strong_correlations=[],
            )

        correlation_df = (
            numeric_dataframe.corr(method=CORRELATION_METHOD)
            .fillna(0.0)
            .round(4)
        )

        matrix = {
            column: {
                other_column: float(correlation_df.loc[column, other_column])
                for other_column in columns
            }
            for column in columns
        }

        strong_correlations = self._get_strong_correlations(
            correlation_df, columns
        )

        return CorrelationMatrixResult(
            columns=columns,
            matrix=matrix,
            strong_correlations=strong_correlations,
        )

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _get_strong_correlations(
        self,
        correlation_df: pd.DataFrame,
        columns: list[str],
    ) -> list[CorrelationPair]:
        """
        Extract column pairs whose absolute correlation meets or exceeds
        STRONG_CORRELATION_THRESHOLD, sorted strongest first.

        Only the upper triangle is scanned (excluding the diagonal) so
        each pair is reported once.
        """

        strong_correlations = []

        for i, column_a in enumerate(columns):
            for column_b in columns[i + 1:]:
                correlation = float(correlation_df.loc[column_a, column_b])

                if abs(correlation) >= STRONG_CORRELATION_THRESHOLD:
                    strong_correlations.append(
                        CorrelationPair(
                            column_a=column_a,
                            column_b=column_b,
                            correlation=correlation,
                        )
                    )

        strong_correlations.sort(
            key=lambda pair: abs(pair.correlation), reverse=True
        )

        return strong_correlations

    def _safe_percentage(self, part: int, whole: int) -> float:
        """
        Calculate a percentage, guarding against division by zero.
        """

        if whole == 0:
            return 0.0

        return round((part / whole) * 100, 2)

    def _get_missing_values(
        self,
        dataframe: pd.DataFrame,
        row_count: int,
    ) -> list[MissingValueInfo]:
        """
        Get missing value counts and percentages per column.
        """

        missing_values = []

        for column in dataframe.columns:
            missing_count = int(dataframe[column].isna().sum())

            missing_values.append(
                MissingValueInfo(
                    column=column,
                    missing_count=missing_count,
                    missing_percentage=self._safe_percentage(
                        missing_count, row_count
                    ),
                )
            )

        return missing_values

    def _get_duplicate_info(
        self,
        dataframe: pd.DataFrame,
        row_count: int,
    ) -> DuplicateInfo:
        """
        Detect duplicate rows and duplicate columns.
        """

        duplicate_row_count = int(dataframe.duplicated().sum())

        return DuplicateInfo(
            duplicate_row_count=duplicate_row_count,
            duplicate_row_percentage=self._safe_percentage(
                duplicate_row_count, row_count
            ),
            duplicate_column_groups=self._get_duplicate_column_groups(dataframe),
        )

    def _get_duplicate_column_groups(
        self,
        dataframe: pd.DataFrame,
    ) -> list[list[str]]:
        """
        Group columns that are exact duplicates of one another.

        Note: this is an O(n^2) column comparison. Acceptable for
        typical datasets; would need a hashing-based approach if this
        agent ever needs to support datasets with thousands of columns.
        """

        groups: list[list[str]] = []
        checked: set[str] = set()

        columns = dataframe.columns.tolist()

        for i, column in enumerate(columns):
            if column in checked:
                continue

            group = [column]

            for other_column in columns[i + 1:]:
                if other_column in checked:
                    continue

                if dataframe[column].equals(dataframe[other_column]):
                    group.append(other_column)
                    checked.add(other_column)

            if len(group) > 1:
                checked.add(column)
                groups.append(group)

        return groups

    def _normalize_column_name(self, column: str) -> str:
        """
        Normalize a column name for identifier keyword matching by
        stripping everything except letters and digits and lowercasing.

        Examples
        --------
        "CustomerID"      -> "customerid"
        "customer_id"     -> "customerid"
        "customer-id"     -> "customerid"
        "Customer Id"     -> "customerid"
        """

        return re.sub(r"[^a-z0-9]", "", str(column).lower())

    def _get_identifier_columns(
        self,
        dataframe: pd.DataFrame,
        row_count: int,
    ) -> list[str]:
        """
        Detect identifier-like columns.

        A column is considered an identifier when its name matches a known
        identifier keyword *exactly* after normalization (not merely a
        substring match) and it has a high ratio of unique values relative
        to the number of rows.
        """

        identifier_columns = []

        if row_count == 0:
            return identifier_columns

        for column in dataframe.columns:
            normalized_name = self._normalize_column_name(column)

            if (
                normalized_name in _NORMALIZED_IDENTIFIER_KEYWORDS
                or normalized_name.endswith("id")
            ):
                unique_ratio = dataframe[column].nunique(dropna=True) / row_count

                if unique_ratio >= HIGH_CARDINALITY_THRESHOLD:
                    identifier_columns.append(column)

        return identifier_columns

    def _get_datetime_columns(
        self,
        dataframe: pd.DataFrame,
    ) -> list[str]:
        """
        Detect columns that are datetime dtype, or string columns whose
        values largely parse as dates.
        """

        datetime_columns = []

        for column in dataframe.columns:
            series = dataframe[column]

            if pd.api.types.is_datetime64_any_dtype(series):
                datetime_columns.append(column)
                continue

            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(
                series
            ):
                if self._is_datetime_like(series):
                    datetime_columns.append(column)

        return datetime_columns

    def _is_datetime_like(self, series: pd.Series) -> bool:
        """
        Sample a string/object series and check whether most values parse
        as dates. Sampling (rather than parsing the full column) keeps this
        fast on large datasets.
        """

        sample = series.dropna().head(DATETIME_PARSE_SAMPLE_SIZE)

        if sample.empty:
            return False

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(sample, errors="coerce")

        success_ratio = parsed.notna().sum() / len(sample)

        return success_ratio >= DATETIME_PARSE_SUCCESS_THRESHOLD

    def _get_high_cardinality_columns(
        self,
        dataframe: pd.DataFrame,
        row_count: int,
        identifier_columns: list[str],
    ) -> list[str]:
        """
        Detect columns with a high ratio of unique values, excluding
        columns already classified as identifiers.
        """

        high_cardinality_columns = []

        if row_count == 0:
            return high_cardinality_columns

        for column in dataframe.columns:
            if column in identifier_columns:
                continue

            unique_ratio = dataframe[column].nunique(dropna=True) / row_count

            if unique_ratio >= HIGH_CARDINALITY_THRESHOLD:
                high_cardinality_columns.append(column)

        return high_cardinality_columns

    def _is_potential_free_text(
        self,
        dataframe: pd.DataFrame,
        column: str,
        row_count: int,
    ) -> bool:
        """
        Determine whether a column looks like free-form text, based on
        dtype and unique value ratio.
        """

        series = dataframe[column]

        if row_count == 0:
            return False

        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            return False

        unique_ratio = series.nunique(dropna=True) / row_count

        return unique_ratio >= TEXT_UNIQUE_RATIO_THRESHOLD

    def _get_numeric_stats(self, series: pd.Series) -> dict:
        """
        Compute mean, median, std, min, max, and IQR-based outlier counts
        for a numeric column. Non-finite values (NaN) are dropped first.

        Outliers are flagged using the standard IQR rule: any value below
        Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
        """

        clean_series = series.dropna()

        if clean_series.empty:
            return {}

        mean = float(clean_series.mean())
        median = float(clean_series.median())
        std = float(clean_series.std()) if len(clean_series) > 1 else 0.0
        minimum = float(clean_series.min())
        maximum = float(clean_series.max())

        outlier_count = 0

        q1 = clean_series.quantile(0.25)
        q3 = clean_series.quantile(0.75)
        iqr = q3 - q1

        if iqr > 0:
            lower_bound = q1 - (OUTLIER_IQR_MULTIPLIER * iqr)
            upper_bound = q3 + (OUTLIER_IQR_MULTIPLIER * iqr)

            outlier_count = int(
                ((clean_series < lower_bound) | (clean_series > upper_bound)).sum()
            )

        return {
            "mean": round(mean, 4),
            "median": round(median, 4),
            "std": round(std, 4),
            "minimum": minimum,
            "maximum": maximum,
            "outlier_count": outlier_count,
            "outlier_percentage": self._safe_percentage(
                outlier_count, len(clean_series)
            ),
        }

    def _get_categorical_stats(self, series: pd.Series) -> dict:
        """
        Compute top value frequencies and the mode for a categorical /
        object column.
        """

        clean_series = series.dropna()

        if clean_series.empty:
            return {}

        value_counts = clean_series.value_counts().head(TOP_VALUES_COUNT)

        top_values = {str(k): int(v) for k, v in value_counts.items()}
        mode = str(value_counts.index[0]) if not value_counts.empty else None

        return {
            "top_values": top_values,
            "mode": mode,
        }

    def _get_column_profiles(
        self,
        dataframe: pd.DataFrame,
        row_count: int,
        identifier_columns: list[str],
        datetime_columns: list[str],
        high_cardinality_columns: list[str],
    ) -> list[ColumnProfile]:
        """
        Build a per-column profiling summary.

        Numeric statistics (mean/median/std/min/max/outliers) are only
        populated for numeric columns. Categorical statistics (top values,
        mode) are only populated for non-identifier, non-datetime
        object/categorical columns. All other columns leave these fields
        as None.
        """

        column_profiles = []

        for column in dataframe.columns:
            series = dataframe[column]
            unique_count = int(series.nunique(dropna=True))
            is_identifier = column in identifier_columns
            is_datetime = column in datetime_columns

            stats: dict = {}

            if (
                pd.api.types.is_numeric_dtype(series)
                and not pd.api.types.is_bool_dtype(series)
                and not is_identifier
            ):
                stats = self._get_numeric_stats(series)
            elif (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
                or pd.api.types.is_bool_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)
            ) and not is_identifier and not is_datetime:
                stats = self._get_categorical_stats(series)

            column_profiles.append(
                ColumnProfile(
                    column=column,
                    dtype=str(series.dtype),
                    unique_count=unique_count,
                    unique_percentage=self._safe_percentage(
                        unique_count, row_count
                    ),
                    is_identifier=is_identifier,
                    is_datetime=is_datetime,
                    is_high_cardinality=column in high_cardinality_columns,
                    is_potential_free_text=self._is_potential_free_text(
                        dataframe, column, row_count
                    ),
                    **stats,
                )
            )

        return column_profiles
