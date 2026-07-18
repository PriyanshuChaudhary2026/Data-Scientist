from pydantic import BaseModel, Field

# ==============================================================
# Duplicate Handler Models
# ==============================================================


class DuplicateHandlingResult(BaseModel):
    """Result of removing duplicate rows and duplicate columns."""

    rows_before: int = Field(..., description="Row count before handling")
    rows_after: int = Field(..., description="Row count after handling")
    duplicate_rows_removed: int = Field(
        ..., description="Number of duplicate rows removed"
    )
    duplicate_columns_removed: list[str] = Field(
        default_factory=list,
        description="Columns removed for being exact duplicates of another column",
    )


# ==============================================================
# Identifier Handler Models
# ==============================================================


class IdentifierHandlingResult(BaseModel):
    """Result of dropping identifier-like columns."""

    identifier_columns_removed: list[str] = Field(
        default_factory=list,
        description="Columns removed for looking like identifiers",
    )


# ==============================================================
# Invalid Value Handler Models
# ==============================================================


class InvalidValueHandlingResult(BaseModel):
    """Result of normalizing invalid placeholder values to NaN."""

    columns_affected: list[str] = Field(
        default_factory=list,
        description="Columns where at least one invalid value was replaced",
    )
    values_replaced: int = Field(
        ..., description="Total number of cells replaced with NaN"
    )


# ==============================================================
# Missing Value Handler Models
# ==============================================================


class ColumnImputationInfo(BaseModel):
    """Describes how a single column's missing values were handled."""

    column: str = Field(..., description="Column name")
    strategy: str = Field(
        ...,
        description=(
            "One of: 'median', 'mode', 'constant', 'column_dropped'"
        ),
    )
    missing_count: int = Field(
        ..., description="Number of missing values before handling"
    )
    fill_value: str | None = Field(
        default=None,
        description="Value used to fill missing entries, if imputed",
    )


class MissingValueHandlingResult(BaseModel):
    """Result of handling missing values across the dataset."""

    rows_before: int = Field(..., description="Row count before handling")
    rows_after: int = Field(..., description="Row count after handling")
    rows_dropped: int = Field(
        ..., description="Rows dropped for being too sparse"
    )
    columns_dropped: list[str] = Field(
        default_factory=list,
        description="Columns dropped for exceeding the missing value threshold",
    )
    imputations: list[ColumnImputationInfo] = Field(
        default_factory=list,
        description="Per-column imputation details",
    )


# ==============================================================
# Datatype Handler Models
# ==============================================================


class ColumnConversionInfo(BaseModel):
    """Describes a single column's dtype conversion."""

    column: str = Field(..., description="Column name")
    original_dtype: str = Field(..., description="Pandas dtype before conversion")
    converted_dtype: str = Field(..., description="Pandas dtype after conversion")


class DatatypeHandlingResult(BaseModel):
    """Result of coercing column datatypes."""

    conversions: list[ColumnConversionInfo] = Field(
        default_factory=list,
        description="Columns whose dtype was changed",
    )


# ==============================================================
# Datetime Handler Models
# ==============================================================


class DatetimeHandlingResult(BaseModel):
    """Result of parsing and expanding datetime columns."""

    datetime_columns_parsed: list[str] = Field(
        default_factory=list,
        description="Columns successfully parsed as datetime",
    )
    derived_features_added: list[str] = Field(
        default_factory=list,
        description="New feature columns created from datetime columns",
    )


# ==============================================================
# Pipeline Models
# ==============================================================


class PreprocessingResult(BaseModel):
    """Complete result of running the preprocessing pipeline."""

    rows_before: int = Field(..., description="Row count before preprocessing")
    columns_before: int = Field(..., description="Column count before preprocessing")
    rows_after: int = Field(..., description="Row count after preprocessing")
    columns_after: int = Field(..., description="Column count after preprocessing")

    duplicates: DuplicateHandlingResult
    identifiers: IdentifierHandlingResult
    invalid_values: InvalidValueHandlingResult
    missing_values: MissingValueHandlingResult
    datatypes: DatatypeHandlingResult
    datetime: DatetimeHandlingResult

    stages_applied: list[str] = Field(
        default_factory=list,
        description="Pipeline stages executed, in execution order",
    )
