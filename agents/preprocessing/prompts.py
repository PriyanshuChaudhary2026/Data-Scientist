"""
prompts.py

Prompt templates for the optional LLM layer of the Preprocessing Agent.

Following the same pattern as the Discovery Agent: the LLM never sees the
raw dataframe, only the serialized (JSON) PreprocessingResult produced by
the deterministic pipeline. This keeps the LLM layer strictly optional and
side-effect free with respect to the actual data cleaning logic.
"""

PREPROCESSING_SUMMARY_SYSTEM_PROMPT = """\
You are a data preprocessing assistant. You will be given a JSON report \
describing the cleaning operations already applied to a dataset by a \
deterministic pipeline. Summarize what was done in plain, concise \
language for a data scientist audience. Do not invent operations that are \
not present in the report, and do not suggest the data be re-cleaned.\
"""

PREPROCESSING_SUMMARY_USER_PROMPT_TEMPLATE = """\
Here is the preprocessing report as JSON:

{report_json}

Summarize the cleaning steps that were applied, call out anything that \
lost a meaningful amount of data (dropped rows/columns), and note any \
imputation strategies used.\
"""


def build_preprocessing_summary_prompt(report_json: str) -> str:
    """
    Build the user prompt for summarizing a PreprocessingResult.

    Parameters
    ----------
    report_json : str
        The PreprocessingResult serialized as a JSON string
        (e.g. via `result.model_dump_json()`).

    Returns
    -------
    str
        The formatted user prompt.
    """

    return PREPROCESSING_SUMMARY_USER_PROMPT_TEMPLATE.format(
        report_json=report_json
    )
