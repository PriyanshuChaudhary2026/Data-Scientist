"""
graph.py

LangGraph wiring for the full workflow: Discovery -> Preprocessing ->
(optional) LLM summary.

Responsibilities
----------------
✔ Define the shared GraphState passed between nodes.
✔ Define one node per agent (thin wrappers — no agent logic lives here).
✔ Make sure the Preprocessing node is handed Discovery's DataProfilingResult
  so it reuses identifier / datetime / high-cardinality detection instead
  of recomputing it (see agents/preprocessing/preprocess_pipeline.py).
✔ Make the LLM summary node fully optional and failure-tolerant: if no
  local Ollama server is reachable, the graph still completes and simply
  records the problem in `errors` instead of crashing.
✔ Compile the graph.

This module DOES NOT
--------------------
✘ Implement any discovery, cleaning, or LLM logic itself.
"""

from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from agents.discovery.agent import DiscoveryAgent
from agents.llm.exceptions import LLMProviderError
from agents.llm.registry import get_llm_provider
from agents.llm.summarizer import PreprocessingSummarizer
from agents.preprocessing.agent import PreprocessingAgent
from agents.preprocessing.config import PreprocessingConfig


class GraphState(TypedDict, total=False):
    """
    State shared across every node in the graph.

    Fields
    ------
    file_path : str
        Path to the raw dataset. Required input.
    target_column : str | None
        Column the user wants to predict.
    is_time_series : bool
        Explicit time-series flag, forwarded to the Discovery Agent.
    preprocessing_config : PreprocessingConfig | None
        Optional override for the preprocessing run configuration.
    use_llm_summary : bool
        Whether to run the optional LLM summary node after preprocessing.
    dataframe : pd.DataFrame
        Populated by the discovery node; the raw loaded dataset.
    discovery_result : dict[str, Any]
        Populated by the discovery node: {"schema", "profile", "ml_task"}.
    cleaned_dataframe : pd.DataFrame
        Populated by the preprocessing node.
    preprocessing_result : Any
        Populated by the preprocessing node (a PreprocessingResult).
    llm_summary : str | None
        Populated by the summary node, if it ran successfully.
    errors : list[str]
        Accumulated non-fatal error messages (e.g. LLM unreachable).
    """

    file_path: str
    target_column: str | None
    is_time_series: bool
    preprocessing_config: PreprocessingConfig | None
    use_llm_summary: bool

    dataframe: pd.DataFrame
    discovery_result: dict[str, Any]
    cleaned_dataframe: pd.DataFrame
    preprocessing_result: Any
    llm_summary: str | None
    errors: list[str]


# ==================================================================
# Nodes
# ==================================================================


def discovery_node(state: GraphState) -> dict:
    """
    Load the raw dataset and run the Discovery Agent over it.
    """

    agent = DiscoveryAgent()

    result = agent.run(
        file_path=state["file_path"],
        target_column=state.get("target_column"),
        is_time_series=state.get("is_time_series", False),
    )

    return {
        "dataframe": result["dataframe"],
        "discovery_result": {
            "schema": result["schema"],
            "profile": result["profile"],
            "ml_task": result["ml_task"],
        },
    }


def preprocessing_node(state: GraphState) -> dict:
    """
    Run the Preprocessing Agent, reusing Discovery's DataProfilingResult
    (identifier / datetime / high-cardinality columns) instead of letting
    the cleaners recompute that detection from scratch.
    """

    agent = PreprocessingAgent()

    discovery_profile = state["discovery_result"]["profile"]

    cleaned_dataframe, preprocessing_result = agent.run(
        state["dataframe"],
        target_column=state.get("target_column"),
        config=state.get("preprocessing_config"),
        discovery_profile=discovery_profile,
    )

    return {
        "cleaned_dataframe": cleaned_dataframe,
        "preprocessing_result": preprocessing_result,
    }


def llm_summary_node(state: GraphState) -> dict:
    """
    Optionally summarize the PreprocessingResult with a local Ollama
    Mistral model. Never raises: if the provider can't be reached (e.g.
    Ollama isn't running), the failure is recorded in `errors` and
    `llm_summary` is left as None so the graph still completes cleanly.
    """

    errors = list(state.get("errors", []))

    try:
        provider = get_llm_provider("ollama_mistral")
        summarizer = PreprocessingSummarizer(provider)
        summary = summarizer.summarize(state["preprocessing_result"])

        return {"llm_summary": summary, "errors": errors}

    except LLMProviderError as exc:
        errors.append(f"LLM summary skipped: {exc}")

        return {"llm_summary": None, "errors": errors}


# ==================================================================
# Routing
# ==================================================================


def _route_after_preprocessing(state: GraphState) -> str:
    """
    Decide whether to run the optional LLM summary node.
    """

    return "summarize" if state.get("use_llm_summary") else "end"


# ==================================================================
# Graph construction
# ==================================================================


def build_graph():
    """
    Build and compile the Discovery -> Preprocessing -> (optional)
    Summary graph.

    Returns
    -------
    CompiledStateGraph
        Call `.invoke(initial_state)` to run it.
    """

    graph = StateGraph(GraphState)

    graph.add_node("discovery", discovery_node)
    graph.add_node("preprocessing", preprocessing_node)
    graph.add_node("summarize", llm_summary_node)

    graph.set_entry_point("discovery")
    graph.add_edge("discovery", "preprocessing")

    graph.add_conditional_edges(
        "preprocessing",
        _route_after_preprocessing,
        {"summarize": "summarize", "end": END},
    )
    graph.add_edge("summarize", END)

    return graph.compile()


def run_pipeline_graph(
    file_path: str,
    target_column: str | None = None,
    is_time_series: bool = False,
    use_llm_summary: bool = False,
    preprocessing_config: PreprocessingConfig | None = None,
) -> GraphState:
    """
    Convenience wrapper: build the graph and run it once.

    Parameters
    ----------
    file_path : str
        Path to the raw dataset.
    target_column : str | None
        Column the user wants to predict.
    is_time_series : bool
        Explicit time-series flag.
    use_llm_summary : bool
        Whether to attempt the optional Ollama Mistral summary step.
    preprocessing_config : PreprocessingConfig | None
        Optional override for the preprocessing run configuration.

    Returns
    -------
    GraphState
        The final state after the graph finishes running.
    """

    compiled_graph = build_graph()

    initial_state: GraphState = {
        "file_path": file_path,
        "target_column": target_column,
        "is_time_series": is_time_series,
        "use_llm_summary": use_llm_summary,
        "preprocessing_config": preprocessing_config,
        "errors": [],
    }

    return compiled_graph.invoke(initial_state)
