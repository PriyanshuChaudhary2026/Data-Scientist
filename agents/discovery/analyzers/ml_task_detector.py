"""
ml_task_detector.py

Responsible for detecting the appropriate machine learning task for a
dataset and recommending evaluation metrics and candidate models.

Responsibilities
----------------
✔ Detect classification, regression, clustering, and time series tasks
✔ Distinguish binary vs. multiclass classification for metric selection
✔ Recommend evaluation metrics for the detected task
✔ Recommend candidate machine learning models for the detected task
✔ Compute a confidence score for the detection

This module DOES NOT
--------------------
✘ Load datasets
✘ Analyze schema (dimensions, dtypes, memory)
✘ Profile dataset contents
✘ Train or evaluate machine learning models
✘ Perform feature engineering
"""

import pandas as pd

from agents.discovery.constants import (
    BINARY_CLASSIFICATION_UNIQUE_COUNT,
    CLASSIFICATION_MAX_UNIQUE_TARGET,
    IMBALANCE_RATIO_MILD_THRESHOLD,
    IMBALANCE_RATIO_MODERATE_THRESHOLD,
    IMBALANCE_RATIO_SEVERE_THRESHOLD,
    IMBALANCE_RESAMPLING_STRATEGIES,
    IMBALANCED_EXTRA_METRICS,
    IMBALANCED_RECOMMENDED_MODELS,
    ML_TASK_CLUSTERING_CONFIDENCE,
    ML_TASK_HIGH_CONFIDENCE,
    ML_TASK_LOW_CONFIDENCE,
    ML_TASK_MEDIUM_CONFIDENCE,
    ML_TASK_REGRESSION_CONFIDENCE,
    ML_TASK_TIME_SERIES_CONFIDENCE,
    REGRESSION_MIN_UNIQUE_TARGET,
)
from agents.discovery.exceptions import MLTaskDetectionError
from agents.discovery.schemas import ClassImbalanceInfo, MLTaskInfo, MLTaskType


class MLTaskDetector:
    """
    Detects the appropriate machine learning task for a dataset.
    """

    def detect(
        self,
        dataframe: pd.DataFrame,
        target_column: str | None = None,
        is_time_series: bool = False,
    ) -> MLTaskInfo:
        """
        Detect the ML task type for a dataset.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataset.
        target_column : str | None
            Column the user wants to predict. If None (or empty), the
            dataset is treated as unsupervised and a clustering task is
            detected.
        is_time_series : bool
            Explicit signal that the dataset should be treated as a time
            series problem. This is deliberately an explicit flag rather
            than something inferred from datetime columns, since a
            datetime column can legitimately appear as an ordinary
            feature in a non-time-series problem — guessing here would
            reintroduce the kind of misclassification bug this detector
            exists to avoid.

        Returns
        -------
        MLTaskInfo
            Structured ML task detection result.

        Raises
        ------
        MLTaskDetectionError
            If the ML task cannot be detected (e.g. an unknown target
            column was supplied).
        """

        try:
            if not target_column:
                return self._detect_unsupervised(is_time_series=is_time_series)

            if target_column not in dataframe.columns:
                raise MLTaskDetectionError(
                    f"Target column '{target_column}' was not found in the dataset."
                )

            return self._detect_supervised(
                dataframe,
                target_column,
                is_time_series=is_time_series,
            )

        except MLTaskDetectionError:
            raise

        except Exception as exc:
            raise MLTaskDetectionError(
                "Failed to detect ML task."
            ) from exc

    # ==========================================================
    # Private Helper Methods
    # ==========================================================

    def _detect_unsupervised(self, is_time_series: bool) -> MLTaskInfo:
        """
        Build the detection result for a dataset without a target column.
        """

        task_type = (
            MLTaskType.TIME_SERIES if is_time_series else MLTaskType.CLUSTERING
        )
        confidence = (
            ML_TASK_TIME_SERIES_CONFIDENCE
            if is_time_series
            else ML_TASK_CLUSTERING_CONFIDENCE
        )

        return MLTaskInfo(
            task_type=task_type,
            supervised=False,
            target_column="",
            target_dtype="",
            evaluation_metrics=self._get_evaluation_metrics(task_type),
            recommended_models=self._get_recommended_models(task_type),
            confidence=confidence,
        )

    def _detect_supervised(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
        is_time_series: bool,
    ) -> MLTaskInfo:
        """
        Build the detection result for a dataset with a target column.
        """

        series = dataframe[target_column]
        target_dtype = str(series.dtype)

        if is_time_series:
            task_type = MLTaskType.TIME_SERIES
            confidence = ML_TASK_TIME_SERIES_CONFIDENCE
        else:
            task_type, confidence = self._classify_target(series)

        class_imbalance = None
        if task_type == MLTaskType.CLASSIFICATION:
            class_imbalance = self._analyze_class_imbalance(series)

        return MLTaskInfo(
            task_type=task_type,
            supervised=True,
            target_column=target_column,
            target_dtype=target_dtype,
            evaluation_metrics=self._get_evaluation_metrics(
                task_type, series, class_imbalance
            ),
            recommended_models=self._get_recommended_models(
                task_type, class_imbalance
            ),
            confidence=confidence,
            class_imbalance=class_imbalance,
        )

    def _analyze_class_imbalance(self, series: pd.Series) -> ClassImbalanceInfo:
        """
        Analyze the class distribution of a categorical/classification
        target and determine whether it is imbalanced.

        Severity buckets (by majority:minority ratio)
        ----------------------------------------------
            ratio < IMBALANCE_RATIO_MILD_THRESHOLD      -> none
            ratio < IMBALANCE_RATIO_MODERATE_THRESHOLD   -> mild
            ratio < IMBALANCE_RATIO_SEVERE_THRESHOLD     -> moderate
            ratio >= IMBALANCE_RATIO_SEVERE_THRESHOLD    -> severe
        """

        clean_series = series.dropna()
        value_counts = clean_series.value_counts()

        class_counts = {str(k): int(v) for k, v in value_counts.items()}
        total = int(value_counts.sum()) or 1
        class_percentages = {
            k: round((v / total) * 100, 2) for k, v in class_counts.items()
        }

        if len(class_counts) < 2 or total == 0:
            return ClassImbalanceInfo(
                is_imbalanced=False,
                severity="none",
                class_counts=class_counts,
                class_percentages=class_percentages,
                majority_class=next(iter(class_counts), ""),
                minority_class=next(iter(class_counts), ""),
                imbalance_ratio=1.0,
                recommended_resampling_strategies=[],
            )

        majority_class = max(class_counts, key=class_counts.get)
        minority_class = min(class_counts, key=class_counts.get)

        majority_count = class_counts[majority_class]
        minority_count = class_counts[minority_class] or 1
        imbalance_ratio = round(majority_count / minority_count, 2)

        if imbalance_ratio < IMBALANCE_RATIO_MILD_THRESHOLD:
            severity = "none"
        elif imbalance_ratio < IMBALANCE_RATIO_MODERATE_THRESHOLD:
            severity = "mild"
        elif imbalance_ratio < IMBALANCE_RATIO_SEVERE_THRESHOLD:
            severity = "moderate"
        else:
            severity = "severe"

        is_imbalanced = severity != "none"
        strategies = (
            IMBALANCE_RESAMPLING_STRATEGIES.get(severity, [])
            if is_imbalanced
            else []
        )

        return ClassImbalanceInfo(
            is_imbalanced=is_imbalanced,
            severity=severity,
            class_counts=class_counts,
            class_percentages=class_percentages,
            majority_class=majority_class,
            minority_class=minority_class,
            imbalance_ratio=imbalance_ratio,
            recommended_resampling_strategies=strategies,
        )

    def _classify_target(self, series: pd.Series) -> tuple[MLTaskType, float]:
        """
        Determine whether a target column represents a classification or
        a regression task.

        Precedence
        ----------
        Categorical / boolean targets are ALWAYS classification, regardless
        of how many unique values they contain.

        For numeric targets, cardinality decides, and classification is
        checked BEFORE regression:

            unique_count <= CLASSIFICATION_MAX_UNIQUE_TARGET -> classification
            unique_count >= REGRESSION_MIN_UNIQUE_TARGET      -> regression

        Checking classification first matters: a numeric target with very
        few unique values (e.g. 0/1 labels stored as integers) must never
        be misclassified as regression purely because its dtype is
        numeric. Values that fall between the two thresholds are resolved
        by dtype instead — floating-point targets lean regression, integer
        targets lean classification — both reported with low confidence
        since the signal is genuinely ambiguous.
        """

        clean_series = series.dropna()
        unique_count = int(clean_series.nunique())

        if self._is_categorical_like(series):
            return MLTaskType.CLASSIFICATION, ML_TASK_HIGH_CONFIDENCE

        if not pd.api.types.is_numeric_dtype(series):
            # Anything else (e.g. unparsed / mixed-type text) defaults to
            # classification with low confidence rather than failing.
            return MLTaskType.CLASSIFICATION, ML_TASK_LOW_CONFIDENCE

        if unique_count <= CLASSIFICATION_MAX_UNIQUE_TARGET:
            confidence = (
                ML_TASK_HIGH_CONFIDENCE
                if unique_count <= BINARY_CLASSIFICATION_UNIQUE_COUNT
                else ML_TASK_MEDIUM_CONFIDENCE
            )
            return MLTaskType.CLASSIFICATION, confidence

        if unique_count >= REGRESSION_MIN_UNIQUE_TARGET:
            return MLTaskType.REGRESSION, ML_TASK_REGRESSION_CONFIDENCE

        # Ambiguous zone: more unique values than a typical classification
        # target, but fewer than the regression threshold.
        if pd.api.types.is_float_dtype(series):
            return MLTaskType.REGRESSION, ML_TASK_LOW_CONFIDENCE

        return MLTaskType.CLASSIFICATION, ML_TASK_LOW_CONFIDENCE

    def _is_categorical_like(self, series: pd.Series) -> bool:
        """
        Determine whether a series is categorical in nature (object,
        string, boolean, or pandas categorical dtype).
        """

        return (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        )

    def _get_evaluation_metrics(
        self,
        task_type: MLTaskType,
        series: pd.Series | None = None,
        class_imbalance: ClassImbalanceInfo | None = None,
    ) -> list[str]:
        """
        Recommend evaluation metrics for a given ML task type.

        For classification, the metric set adapts to whether the target
        is binary or multiclass when the target series is available.
        When the target is imbalanced, plain accuracy becomes misleading,
        so imbalance-aware metrics (balanced_accuracy, MCC, PR-AUC) are
        appended rather than replacing the base set.
        """

        if task_type == MLTaskType.CLASSIFICATION:
            metrics = ["accuracy", "precision", "recall", "f1_score"]

            if series is not None:
                unique_count = int(series.dropna().nunique())

                if unique_count <= BINARY_CLASSIFICATION_UNIQUE_COUNT:
                    metrics.append("roc_auc")
                else:
                    metrics.append("roc_auc_ovr")
            else:
                metrics.append("roc_auc")

            if class_imbalance is not None and class_imbalance.is_imbalanced:
                for extra_metric in IMBALANCED_EXTRA_METRICS:
                    if extra_metric not in metrics:
                        metrics.append(extra_metric)

            return metrics

        if task_type == MLTaskType.REGRESSION:
            return ["mae", "mse", "rmse", "r2_score"]

        if task_type == MLTaskType.CLUSTERING:
            return [
                "silhouette_score",
                "davies_bouldin_score",
                "calinski_harabasz_score",
            ]

        if task_type == MLTaskType.TIME_SERIES:
            return ["mae", "rmse", "mape"]

        return []

    def _get_recommended_models(
        self,
        task_type: MLTaskType,
        class_imbalance: ClassImbalanceInfo | None = None,
    ) -> list[str]:
        """
        Recommend candidate machine learning models for a given ML task
        type.

        When the classification target is imbalanced, class-weight-aware
        and resampling-friendly model variants are recommended instead
        of the plain defaults, since unweighted models tend to collapse
        toward predicting the majority class.
        """

        if task_type == MLTaskType.CLASSIFICATION:
            if class_imbalance is not None and class_imbalance.is_imbalanced:
                return list(IMBALANCED_RECOMMENDED_MODELS)

            return [
                "LogisticRegression",
                "RandomForestClassifier",
                "GradientBoostingClassifier",
                "XGBoostClassifier",
                "SVC",
            ]

        if task_type == MLTaskType.REGRESSION:
            return [
                "LinearRegression",
                "RandomForestRegressor",
                "GradientBoostingRegressor",
                "XGBoostRegressor",
                "SVR",
            ]

        if task_type == MLTaskType.CLUSTERING:
            return [
                "KMeans",
                "DBSCAN",
                "AgglomerativeClustering",
                "GaussianMixture",
            ]

        if task_type == MLTaskType.TIME_SERIES:
            return [
                "ARIMA",
                "SARIMA",
                "Prophet",
                "XGBoostRegressor",
            ]

        return []
