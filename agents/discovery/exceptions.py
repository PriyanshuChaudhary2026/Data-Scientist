"""
exceptions.py

Custom exceptions for the Discovery Agent.
"""


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the dataset file cannot be found."""


class UnsupportedFileFormatError(ValueError):
    """Raised when the dataset format is not supported."""


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded."""


class DataProfilingError(Exception):
    """Raised when a dataset cannot be profiled."""


class MLTaskDetectionError(Exception):
    """Raised when the ML task type cannot be detected."""
