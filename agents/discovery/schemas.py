from pydantic import BaseModel, Field


class DatasetSize(BaseModel):
    """Stores dataset dimensions."""

    rows: int = Field(..., description="Total number of rows")
    columns: int = Field(..., description="Total number of columns")


class MemoryInfo(BaseModel):
    """Stores dataset memory usage."""

    bytes: int = Field(..., description="Memory usage in bytes")
    megabytes: float = Field(..., description="Memory usage in MB")


class SchemaAnalysisResult(BaseModel):
    """Complete schema analysis result."""

    dataset_size: DatasetSize
    column_names: list[str]
    column_types: dict[str, str]
    memory: MemoryInfo


# ==============================================================
# Data Profiler Models
# ==============================================================


class MissingValueInfo(BaseModel):
    """Stores missing value details for a single column."""

    column: str = Field(..., description="Column name")
    missing_count: int = Field(..., description="Number of missing values")
    missing_percentage: float = Field(
        ..., description="Percentage of missing values"
    )


class DuplicateInfo(BaseModel):
    """Stores duplicate row and duplicate column information."""

    duplicate_row_count: int = Field(
        ..., description="Number of duplicate rows"
    )
    duplicate_row_percentage: float = Field(
        ..., description="Percentage of duplicate rows"
    )
    duplicate_column_groups: list[list[str]] = Field(
        default_factory=list,
        description="Groups of columns that are exact duplicates of one another",
    )


class ColumnProfile(BaseModel):
    """Stores a per-column profiling summary."""

    column: str = Field(..., description="Column name")
    dtype: str = Field(..., description="Pandas dtype of the column")
    unique_count: int = Field(..., description="Number of unique values")
    unique_percentage: float = Field(
        ..., description="Percentage of unique values"
    )
    is_identifier: bool = Field(
        ..., description="Whether the column looks like an identifier"
    )
    is_datetime: bool = Field(
        ..., description="Whether the column is datetime-like"
    )
    is_high_cardinality: bool = Field(
        ..., description="Whether the column has high cardinality"
    )
    is_potential_free_text: bool = Field(
        ..., description="Whether the column looks like free-form text"
    )

    # Populated only for numeric columns
    mean: float | None = Field(default=None, description="Mean value")
    median: float | None = Field(default=None, description="Median value")
    std: float | None = Field(default=None, description="Standard deviation")
    minimum: float | None = Field(default=None, description="Minimum value")
    maximum: float | None = Field(default=None, description="Maximum value")
    outlier_count: int | None = Field(
        default=None, description="Number of IQR-based outliers"
    )
    outlier_percentage: float | None = Field(
        default=None, description="Percentage of IQR-based outliers"
    )
    variance: float | None = Field(
    default=None,
    description="Variance",
    )

    q1: float | None = Field(
        default=None,
        description="25th percentile",
    )

    q3: float | None = Field(
        default=None,
        description="75th percentile",
    )

    iqr: float | None = Field(
        default=None,
        description="Interquartile range",
    )

    # Populated only for categorical / object columns
    top_values: dict[str, int] | None = Field(
        default=None, description="Most frequent values and their counts"
    )
    mode: str | None = Field(default=None, description="Most frequent value")


class CorrelationPair(BaseModel):
    """Stores a single pair of correlated columns."""

    column_a: str = Field(..., description="First column name")
    column_b: str = Field(..., description="Second column name")
    correlation: float = Field(
        ..., description="Pearson correlation coefficient between the pair"
    )


class CorrelationMatrixResult(BaseModel):
    """Complete correlation matrix result."""

    columns: list[str] = Field(
        ..., description="Numeric columns included in the correlation matrix"
    )
    matrix: dict[str, dict[str, float]] = Field(
        ..., description="Pearson correlation matrix keyed by column name"
    )
    strong_correlations: list[CorrelationPair] = Field(
        default_factory=list,
        description=(
            "Column pairs whose absolute correlation meets or exceeds the "
            "configured strong-correlation threshold, sorted strongest first"
        ),
    )


class DataProfilingResult(BaseModel):
    """Complete data profiling result."""

    missing_values: list[MissingValueInfo]
    total_missing_cells: int
    total_missing_percentage: float
    duplicates: DuplicateInfo
    identifier_columns: list[str]
    datetime_columns: list[str]
    high_cardinality_columns: list[str]
    column_profiles: list[ColumnProfile]
    correlation_matrix: CorrelationMatrixResult | None = Field(
        default=None,
        description="Pearson correlation matrix across numeric columns",
    )





from enum import Enum

# ==============================================================
# ML Task Detector Models
# ==============================================================


class MLTaskType(str, Enum):
    """Supported machine learning task types."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"
    TIME_SERIES = "time_series"


class ClassImbalanceInfo(BaseModel):
    """Stores class imbalance analysis for a classification target."""

    is_imbalanced: bool = Field(
        ...,
        description="Whether the target distribution is considered imbalanced",
    )

    severity: str = Field(
        ...,
        description="One of: 'none', 'mild', 'moderate', 'severe'",
    )

    class_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Count of samples per class label",
    )

    class_percentages: dict[str, float] = Field(
        default_factory=dict,
        description="Percentage of samples per class label",
    )

    majority_class: str = Field(
        default="",
        description="Label of the majority class",
    )

    minority_class: str = Field(
        default="",
        description="Label of the minority class",
    )

    imbalance_ratio: float = Field(
        default=1.0,
        description="Ratio of majority class count to minority class count",
    )

    recommended_resampling_strategies: list[str] = Field(
        default_factory=list,
        description="Suggested strategies to address the imbalance",
    )


class MLTaskInfo(BaseModel):
    """Stores machine learning task detection results."""

    task_type: MLTaskType = Field(
        ...,
        description="Detected machine learning task",
    )

    supervised: bool = Field(
        ...,
        description="Whether the task is supervised",
    )

    target_column: str = Field(
        ...,
        description="Target column selected by the user",
    )

    target_dtype: str = Field(
        ...,
        description="Data type of the target column",
    )

    evaluation_metrics: list[str] = Field(
        default_factory=list,
        description="Recommended evaluation metrics for the detected task",
    )

    recommended_models: list[str] = Field(
        default_factory=list,
        description="Recommended machine learning models",
    )

    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score of the detected task",
    )

    class_imbalance: ClassImbalanceInfo | None = Field(
        default=None,
        description=(
            "Class imbalance analysis, populated only for classification "
            "tasks with a known target column"
        ),
    )