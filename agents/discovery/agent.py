from agents.discovery.analyzers.dataset_loader import DatasetLoader
from agents.discovery.analyzers.schema_analyzer import SchemaAnalyzer
from agents.discovery.analyzers.data_profiler import DataProfiler
from agents.discovery.analyzers.ml_task_detector import MLTaskDetector


class DiscoveryAgent:
    """
    Discovery Agent

    Orchestrates the complete discovery workflow.
    """

    def __init__(self) -> None:
        self.loader = DatasetLoader()
        self.schema_analyzer = SchemaAnalyzer()
        self.data_profiler = DataProfiler()
        self.ml_task_detector = MLTaskDetector()

    def run(
        self,
        file_path: str,
        target_column: str | None = None,
        is_time_series: bool = False,
    ):

        # ----------------------------------------
        # Load dataset
        # ----------------------------------------
        dataframe = self.loader.load(file_path)

        # ----------------------------------------
        # Analyze schema
        # ----------------------------------------
        schema = self.schema_analyzer.analyze(dataframe)

        # ----------------------------------------
        # Profile dataset
        # ----------------------------------------
        profile = self.data_profiler.profile(dataframe)

        # ----------------------------------------
        # Detect ML task
        # ----------------------------------------
        ml_task = self.ml_task_detector.detect(
            dataframe,
            target_column=target_column,
            is_time_series=is_time_series,
        )

        return {
            "dataframe": dataframe,
            "schema": schema,
            "profile": profile,
            "ml_task": ml_task,
        }