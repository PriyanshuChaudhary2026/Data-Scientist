"""
constants.py

Global constants used throughout the Preprocessing Agent.
"""

# ==============================================================
# Duplicate Handler
# ==============================================================

DUPLICATE_ROW_KEEP_STRATEGY = "first"

# ==============================================================
# Identifier Handler
# ==============================================================

# Column names matching these (after normalization: lowercased, stripped of
# anything that isn't a letter or digit) are treated as identifier columns
# and dropped rather than fed to the model, mirroring the Discovery Agent's
# identifier detection so both agents agree on what counts as an ID column.
IDENTIFIER_KEYWORDS = (
    "id",
    "identifier",
    "customerid",
    "userid",
    "employeeid",
    "orderid",
    "invoiceid",
    "transactionid",
    "uuid",
    "guid",
    "code",
    "key",
)

# ==============================================================
# Invalid Value Handler
# ==============================================================

# Strings that show up in raw data meaning "no value" but that pandas will
# not automatically treat as NaN.
INVALID_VALUE_TOKENS = (
    "",
    " ",
    "na",
    "n/a",
    "n\\a",
    "null",
    "none",
    "nan",
    "nil",
    "-",
    "--",
    "?",
    "unknown",
    "undefined",
)

# Numeric sentinel values commonly used to encode missing data.
INVALID_NUMERIC_SENTINELS = (
    -999,
    -9999,
    9999,
    999999,
)

# ==============================================================
# Missing Value Handler
# ==============================================================

# Column-level missing percentage above which imputing is considered
# unreliable and dropping the column is preferred instead.
MISSING_VALUE_DROP_COLUMN_THRESHOLD = 0.60

# Row-level missing percentage above which a row is considered too sparse
# to be useful and is dropped instead of imputed.
MISSING_VALUE_DROP_ROW_THRESHOLD = 0.80

NUMERIC_IMPUTATION_STRATEGY = "median"

CATEGORICAL_IMPUTATION_STRATEGY = "mode"

CATEGORICAL_IMPUTATION_FALLBACK = "missing"

# ==============================================================
# Datatype Handler
# ==============================================================

# Values (case-insensitive, after stripping whitespace) that are coerced to
# Python booleans when a column looks boolean-like.
BOOLEAN_TRUE_VALUES = ("true", "yes", "y", "1", "t")

BOOLEAN_FALSE_VALUES = ("false", "no", "n", "0", "f")

# Fraction of non-null values that must successfully parse as numeric for an
# object column to be converted to a numeric dtype.
NUMERIC_COERCION_SUCCESS_THRESHOLD = 0.90

# Fraction of non-null values that must fall inside the boolean value sets
# above for an object column to be converted to a boolean dtype.
BOOLEAN_COERCION_SUCCESS_THRESHOLD = 0.95

# ==============================================================
# Datetime Handler
# ==============================================================

DATETIME_PARSE_SAMPLE_SIZE = 100

DATETIME_PARSE_SUCCESS_THRESHOLD = 0.90

# Extracted calendar features derived from each detected datetime column.
DATETIME_DERIVED_FEATURES = (
    "year",
    "month",
    "day",
    "day_of_week",
    "is_weekend",
)

# ==============================================================
# Pipeline
# ==============================================================

# Deliberate stage order. Rationale:
#   1. duplicates      - remove exact duplicate rows/columns first so every
#                         later stage operates on unique records only and
#                         statistics (missing %, cardinality, etc.) aren't
#                         skewed by repeated rows.
#   2. identifiers      - drop ID-like columns early since they carry no
#                         predictive signal and would otherwise pollute
#                         "high cardinality" or "invalid value" heuristics
#                         in later stages.
#   3. invalid_values   - normalize sentinel/placeholder strings to real
#                         NaNs *before* missing value handling so the
#                         missing value handler sees the true missing rate.
#   4. missing_values   - impute/drop based on the now-accurate missing
#                         rate, before dtype coercion so imputed values are
#                         available when inferring column types.
#   5. datatypes        - coerce object columns to numeric/boolean once
#                         values are clean and complete.
#   6. datetime         - parse and expand datetime columns last, since
#                         feature derivation (year/month/day-of-week) should
#                         run on the final, cleaned column values.
PIPELINE_STAGE_ORDER = (
    "duplicates",
    "identifiers",
    "invalid_values",
    "missing_values",
    "datatypes",
    "datetime",
)
