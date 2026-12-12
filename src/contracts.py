"""Framework-free base classes for the rating experiment.

This module is imported by the concrete services. It is not run directly.
"""

from abc import ABC, abstractmethod

from code.src.records import (
    CandidateRequest,
    CandidateResult,
    ConfigLoadRequest,
    EvaluateRequest,
    ExperimentRequest,
    ExperimentResult,
    LoadRequest,
    LoadResult,
    MetricReport,
    MetricsWriteRequest,
    MetricsWriteResult,
    RecommendRequest,
    RecommendResult,
    SpeedBenchmarkRequest,
    SpeedBenchmarkResult,
    SplitRequest,
    SplitResult,
    AppConfig,
)


class BaseConfigLoader(ABC):
    """Loads the process configuration.

    Instance attributes:
        name (str): Name of this loader.
    """

    def __init__(self, name: str) -> None:
        """Store the loader name.

        Args:
            name (str): Name of this loader.
        """

        self.name = name

    @abstractmethod
    def run(self, request: ConfigLoadRequest) -> AppConfig:
        """Load YAML and environment values into the frozen config.

        Args:
            request (ConfigLoadRequest): Names of the env and YAML files.

        Returns:
            AppConfig: The immutable config assigned to the process.
        """


class BaseLoader(ABC):
    """Reads source files into tables.

    Instance attributes:
        name (str): Name of this loader.
    """

    def __init__(self, name: str) -> None:
        """Store the loader name.

        Args:
            name (str): Name of this loader.
        """

        self.name = name

    @abstractmethod
    def run(self, request: LoadRequest) -> LoadResult:
        """Read the dataset and write the joined ratings table.

        Args:
            request (LoadRequest): Output locations.

        Returns:
            LoadResult: Paths and row counts.
        """


class BaseSplitter(ABC):
    """Splits ratings into train and test.

    Instance attributes:
        name (str): Name of this splitter.
    """

    def __init__(self, name: str) -> None:
        """Store the splitter name.

        Args:
            name (str): Name of this splitter.
        """

        self.name = name

    @abstractmethod
    def run(self, request: SplitRequest) -> SplitResult:
        """Hold out part of each user's ratings.

        Args:
            request (SplitRequest): Input table and output paths.

        Returns:
            SplitResult: Train and test paths and counts.
        """


class BaseCandidateBuilder(ABC):
    """Builds the shared movie lists used for ranking metrics.

    Instance attributes:
        name (str): Name of this builder.
    """

    def __init__(self, name: str) -> None:
        """Store the builder name.

        Args:
            name (str): Name of this builder.
        """

        self.name = name

    @abstractmethod
    def run(self, request: CandidateRequest) -> CandidateResult:
        """Build one candidate list per user.

        Args:
            request (CandidateRequest): Train, test, catalog, and output path.

        Returns:
            CandidateResult: Path and row count of the shared lists.
        """


class BaseRecommender(ABC):
    """Predicts ratings for held-out pairs and candidate movies.

    Instance attributes:
        name (str): Name of this model, copied into the metrics file.
    """

    def __init__(self, name: str) -> None:
        """Store the model name.

        Args:
            name (str): Name of this model.
        """

        self.name = name

    @abstractmethod
    def run(self, request: RecommendRequest) -> RecommendResult:
        """Fit on training ratings and write predictions.

        Args:
            request (RecommendRequest): Train, test, candidates, and output paths.

        Returns:
            RecommendResult: Paths of the two prediction tables.
        """


class BaseEvaluator(ABC):
    """Scores prediction tables.

    Instance attributes:
        name (str): Name of this evaluator.
    """

    def __init__(self, name: str) -> None:
        """Store the evaluator name.

        Args:
            name (str): Name of this evaluator.
        """

        self.name = name

    @abstractmethod
    def run(self, request: EvaluateRequest) -> MetricReport:
        """Compute ranking and rating-error scores for one model.

        Args:
            request (EvaluateRequest): Observed ratings and predictions.

        Returns:
            MetricReport: Precision, recall, F1, diversity, RMSE, and MAE.
        """


class BaseMetricsWriter(ABC):
    """Writes metric reports to disk.

    Instance attributes:
        name (str): Name of this writer.
    """

    def __init__(self, name: str) -> None:
        """Store the writer name.

        Args:
            name (str): Name of this writer.
        """

        self.name = name

    @abstractmethod
    def run(self, request: MetricsWriteRequest) -> MetricsWriteResult:
        """Write one YAML file for the comparison.

        Args:
            request (MetricsWriteRequest): Destination and reports.

        Returns:
            MetricsWriteResult: Path and report count.
        """


class BaseExperiment(ABC):
    """Runs the full comparison.

    Instance attributes:
        name (str): Name of this experiment.
    """

    def __init__(self, name: str) -> None:
        """Store the experiment name.

        Args:
            name (str): Name of this experiment.
        """

        self.name = name

    @abstractmethod
    def run(self, request: ExperimentRequest) -> ExperimentResult:
        """Load data, fit every model, and write the metrics file.

        Args:
            request (ExperimentRequest): Destination of the metrics file.

        Returns:
            ExperimentResult: Metrics path and the per-model reports.
        """


class BaseNeighborBenchmark(ABC):
    """Times exact neighbor search against bucketed random projection.

    The base class has no Spark or scikit-learn dependency. A child class
    implements the timed searches.

    Instance attributes:
        name (str): Name of this benchmark.
    """

    def __init__(self, name: str) -> None:
        """Store the benchmark name.

        Args:
            name (str): Name of this benchmark.
        """

        self.name = name

    @abstractmethod
    def run(self, request: SpeedBenchmarkRequest) -> SpeedBenchmarkResult:
        """Time both searches at each configured user count and write the YAML file.

        Args:
            request (SpeedBenchmarkRequest): Destination of the speed file.

        Returns:
            SpeedBenchmarkResult: Path and one row per sample size and method.
        """
