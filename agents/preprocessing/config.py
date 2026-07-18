"""
config.py

Runtime configuration for the Preprocessing Agent.

This mirrors the Discovery Agent's convention of keeping tunable behavior
(as opposed to fixed constants) in a small dataclass that callers can
override per-run, rather than editing constants.py directly.
"""

from dataclasses import dataclass, field

from agents.preprocessing.constants import (
    MISSING_VALUE_DROP_COLUMN_THRESHOLD,
    MISSING_VALUE_DROP_ROW_THRESHOLD,
    PIPELINE_STAGE_ORDER,
)


@dataclass
class PreprocessingConfig:
    """
    Configuration for a single preprocessing run.

    Attributes
    ----------
    stages : tuple[str, ...]
        Which pipeline stages to run, and in what order. Defaults to the
        full, deliberately-ordered pipeline defined in constants.py.
    missing_value_drop_column_threshold : float
        Column-level missing percentage above which a column is dropped
        instead of imputed.
    missing_value_drop_row_threshold : float
        Row-level missing percentage above which a row is dropped instead
        of imputed.
    drop_identifier_columns : bool
        Whether identifier-like columns should be dropped. Disabled only
        in cases where an ID column is needed downstream (e.g. re-joining
        predictions back to source records).
    protected_columns : list[str]
        Columns that should never be dropped or altered by any cleaner
        (e.g. the target column), regardless of what heuristics suggest.
    """

    stages: tuple[str, ...] = PIPELINE_STAGE_ORDER
    missing_value_drop_column_threshold: float = MISSING_VALUE_DROP_COLUMN_THRESHOLD
    missing_value_drop_row_threshold: float = MISSING_VALUE_DROP_ROW_THRESHOLD
    drop_identifier_columns: bool = True
    protected_columns: list[str] = field(default_factory=list)
