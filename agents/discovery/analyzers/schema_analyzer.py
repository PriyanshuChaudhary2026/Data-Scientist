"""
schema_analyzer.py

Responsible for analyzing the structural metadata of a dataset.

Responsibilities
----------------
✔ Dataset dimensions
✔ Column names
✔ Column data types
✔ Memory usage

This module DOES NOT
--------------------
✘ Detect missing values
✘ Detect duplicate rows
✘ Detect duplicate columns
✘ Detect identifier columns
✘ Detect datetime columns
✘ Detect ML task
✘ Profile the dataset
"""

import pandas as pd

from agents.discovery.schemas import (
    DatasetSize,
    MemoryInfo,
    SchemaAnalysisResult,
)


class SchemaAnalyzer:
    """
    Analyzes the structural metadata of a dataset.
    """

    def analyze(self, dataframe: pd.DataFrame) -> SchemaAnalysisResult:
        """
        Analyze the schema of a dataset.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.

        Returns
        -------
        SchemaAnalysisResult
            Structured schema metadata.
        """

        return SchemaAnalysisResult(
            dataset_size=self._get_dataset_size(dataframe),
            column_names=self._get_column_names(dataframe),
            column_types=self._get_column_types(dataframe),
            memory=self._get_memory_info(dataframe),
        )

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _get_dataset_size(
        self,
        dataframe: pd.DataFrame,
    ) -> DatasetSize:
        """
        Get dataset dimensions.
        """

        return DatasetSize(
            rows=dataframe.shape[0],
            columns=dataframe.shape[1],
        )

    def _get_column_names(
        self,
        dataframe: pd.DataFrame,
    ) -> list[str]:
        """
        Get all column names.
        """

        return dataframe.columns.tolist()

    def _get_column_types(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, str]:
        """
        Get pandas datatype of every column.

        Example
        -------
        {
            "Age": "int64",
            "Salary": "float64",
            "Gender": "object"
        }
        """

        return {
            column: str(dtype)
            for column, dtype in dataframe.dtypes.items()
        }

    def _get_memory_info(
        self,
        dataframe: pd.DataFrame,
    ) -> MemoryInfo:
        """
        Calculate dataset memory usage.
        """

        memory_bytes = int(
            dataframe.memory_usage(deep=True).sum()
        )

        memory_mb = round(
            memory_bytes / (1024 * 1024),
            2,
        )

        return MemoryInfo(
            bytes=memory_bytes,
            megabytes=memory_mb,
        )