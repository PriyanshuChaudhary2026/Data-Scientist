"""
exceptions.py

Custom exceptions for the Preprocessing Agent.
"""


class PreprocessingError(Exception):
    """Base exception for all Preprocessing Agent errors."""


class DuplicateHandlingError(PreprocessingError):
    """Raised when duplicate rows/columns cannot be handled."""


class IdentifierHandlingError(PreprocessingError):
    """Raised when identifier columns cannot be handled."""


class InvalidValueHandlingError(PreprocessingError):
    """Raised when invalid value normalization fails."""


class MissingValueHandlingError(PreprocessingError):
    """Raised when missing values cannot be handled."""


class DatatypeHandlingError(PreprocessingError):
    """Raised when column datatypes cannot be coerced."""


class DatetimeHandlingError(PreprocessingError):
    """Raised when datetime columns cannot be parsed or expanded."""


class PreprocessingPipelineError(PreprocessingError):
    """Raised when the preprocessing pipeline fails to complete."""
