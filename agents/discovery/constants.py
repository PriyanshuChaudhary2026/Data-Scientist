"""
constants.py

Global constants used throughout the Discovery Agent.
"""

#Loaders for supported file formats
import pandas as pd

SUPPORTED_FILE_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".xlsx",
    ".xls",
    ".parquet",
    ".json",
}

READERS = {
    ".csv": pd.read_csv,
    ".tsv": lambda path: pd.read_csv(path, sep="\t"),
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
    ".parquet": pd.read_parquet,
    ".json": pd.read_json,
}



# Schema Analyzer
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

HIGH_CARDINALITY_THRESHOLD = 0.90

TEXT_UNIQUE_RATIO_THRESHOLD = 0.50

# Data Profiler
DATETIME_PARSE_SAMPLE_SIZE = 100

DATETIME_PARSE_SUCCESS_THRESHOLD = 0.90

OUTLIER_IQR_MULTIPLIER = 1.5

TOP_VALUES_COUNT = 5

# Correlation Matrix
CORRELATION_METHOD = "pearson"

STRONG_CORRELATION_THRESHOLD = 0.70

# ML Task Detector
CLASSIFICATION_MAX_UNIQUE_TARGET = 20

REGRESSION_MIN_UNIQUE_TARGET = 30

BINARY_CLASSIFICATION_UNIQUE_COUNT = 2

ML_TASK_HIGH_CONFIDENCE = 0.95

ML_TASK_MEDIUM_CONFIDENCE = 0.85

ML_TASK_LOW_CONFIDENCE = 0.50

ML_TASK_REGRESSION_CONFIDENCE = 0.90

ML_TASK_CLUSTERING_CONFIDENCE = 0.60

ML_TASK_TIME_SERIES_CONFIDENCE = 0.80

# Class Imbalance (Classification targets only)
# imbalance_ratio = majority_class_count / minority_class_count
IMBALANCE_RATIO_MILD_THRESHOLD = 1.5

IMBALANCE_RATIO_MODERATE_THRESHOLD = 3.0

IMBALANCE_RATIO_SEVERE_THRESHOLD = 10.0

IMBALANCED_EXTRA_METRICS = [
    "balanced_accuracy",
    "matthews_corrcoef",
    "pr_auc",
]

IMBALANCED_RECOMMENDED_MODELS = [
    "RandomForestClassifier(class_weight='balanced')",
    "XGBoostClassifier(scale_pos_weight)",
    "LogisticRegression(class_weight='balanced')",
    "BalancedRandomForestClassifier",
]

IMBALANCE_RESAMPLING_STRATEGIES = {
    "mild": ["class_weight balancing"],
    "moderate": [
        "class_weight balancing",
        "SMOTE (oversampling)",
        "random undersampling of majority class",
    ],
    "severe": [
        "SMOTE / ADASYN (oversampling)",
        "combined over+under sampling (e.g. SMOTETomek)",
        "class_weight balancing",
        "anomaly/one-class approaches if extreme (>50:1)",
    ],
}
