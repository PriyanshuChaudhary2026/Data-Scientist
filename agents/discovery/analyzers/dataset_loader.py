"""
loader.py

This module is responsible for loading datasets into a Pandas DataFrame.

Responsibilities
----------------
✔ Check whether the dataset exists.
✔ Verify the file format is supported.
✔ Load the dataset.
✔ Return a Pandas DataFrame.

This module DOES NOT
--------------------
✘ Validate dataset contents.
✘ Analyze schema.
✘ Modify the dataset.
✘ Perform preprocessing.
✘ Handle missing values.
"""

from pathlib import Path
from typing import Union

import pandas as pd

from agents.discovery.constants import READERS, SUPPORTED_FILE_EXTENSIONS
from agents.discovery.exceptions import (
    DatasetLoadError,
    DatasetNotFoundError,
    UnsupportedFileFormatError,
)


class DatasetLoader:
    """
    Loads datasets into a Pandas DataFrame.

    Supported formats
    -----------------
    - CSV (.csv)
    - TSV (.tsv)
    - Excel (.xlsx, .xls)
    - Parquet (.parquet)
    - JSON (.json)

    Future Support
    --------------
    - SQL Databases
    - Feather
    - ORC
    - Avro
    """

    def load(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load a dataset into a Pandas DataFrame.

        Parameters
        ----------
        file_path : str | Path
            Path to the dataset.

        Returns
        -------
        pd.DataFrame
            Loaded dataset.

        Raises
        ------
        DatasetNotFoundError
            If the dataset file does not exist.

        UnsupportedFileFormatError
            If the file format is not supported.

        DatasetLoadError
            If the dataset cannot be loaded.
        """

        # ---------------------------------------------------------
        # Convert input to Path object
        # ---------------------------------------------------------
        path = Path(file_path)

        # ---------------------------------------------------------
        # Check if file exists
        # ---------------------------------------------------------
        if not path.exists():
            raise DatasetNotFoundError(
                f"Dataset not found: '{path}'"
            )

        # ---------------------------------------------------------
        # Check whether it is actually a file
        # ---------------------------------------------------------
        if not path.is_file():
            raise DatasetNotFoundError(
                f"'{path}' is not a valid file."
            )

        # ---------------------------------------------------------
        # Detect file extension
        # ---------------------------------------------------------
        extension = path.suffix.lower()

        # ---------------------------------------------------------
        # Verify supported extension
        # ---------------------------------------------------------
        if extension not in SUPPORTED_FILE_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_FILE_EXTENSIONS))

            raise UnsupportedFileFormatError(
                f"Unsupported file format '{extension}'. "
                f"Supported formats: {supported}"
            )

        # ---------------------------------------------------------
        # Retrieve appropriate reader
        # ---------------------------------------------------------
        reader = READERS.get(extension)

        if reader is None:
            raise UnsupportedFileFormatError(
                f"No reader available for '{extension}' files."
            )

        # ---------------------------------------------------------
        # Load dataset
        # ---------------------------------------------------------
        try:
            dataframe = reader(path)

        except Exception as exc:
            raise DatasetLoadError(
                f"Failed to load dataset '{path}'."
            ) from exc

        # ---------------------------------------------------------
        # Ensure DataFrame is returned
        # ---------------------------------------------------------
        if not isinstance(dataframe, pd.DataFrame):
            raise DatasetLoadError(
                "Reader did not return a pandas DataFrame."
            )

        return dataframe