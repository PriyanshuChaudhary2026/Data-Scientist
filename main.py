import json

from agents.graph import run_pipeline_graph


def main():

    # Set to True to also generate a plain-language summary via a local
    # Ollama server running the `mistral` model (ollama pull mistral &&
    # ollama serve). If Ollama isn't running, the graph still completes
    # normally and the reason is recorded under "errors" below.
    USE_LLM_SUMMARY = False

    final_state = run_pipeline_graph(
        file_path="data/customer_churn_dataset-training-master.csv",
        target_column="Churn",
        use_llm_summary=USE_LLM_SUMMARY,
    )

    output = {
        "schema": final_state["discovery_result"]["schema"].model_dump(),
        "profile": final_state["discovery_result"]["profile"].model_dump(),
        "ml_task": final_state["discovery_result"]["ml_task"].model_dump(),
        "preprocessing": final_state["preprocessing_result"].model_dump(),
        "llm_summary": final_state.get("llm_summary"),
        "errors": final_state.get("errors", []),
    }

    print(json.dumps(output, indent=4))

    print(
        f"\nCleaned dataframe shape: {final_state['cleaned_dataframe'].shape}"
    )


if __name__ == "__main__":
    main()
