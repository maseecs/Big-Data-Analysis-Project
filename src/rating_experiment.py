"""Run loading, the three models, and the shared evaluation.

This module is imported by code.main. It is not run directly.
"""

from dataclasses import replace
from pathlib import Path

from pyspark.sql import functions as F

import code.src.settings as settings
from code.src.contracts import (
    BaseCandidateBuilder,
    BaseEvaluator,
    BaseExperiment,
    BaseLoader,
    BaseMetricsWriter,
    BaseRecommender,
    BaseSplitter,
)
from code.src.records import (
    CandidateRequest,
    ExperimentRequest,
    ExperimentResult,
    EvaluateRequest,
    LoadRequest,
    LoadResult,
    MetricsWriteRequest,
    RecommendRequest,
    RecommendResult,
    SplitRequest,
    SplitResult,
)
from code.src.spark_runtime import open_spark, read_table


def parse_saved_seconds(text: str) -> float:
    """Read one duration from the metrics file.

    Args:
        text (str): The value after the colon. not_measured means the duration was not stored.

    Returns:
        float: Seconds, or a negative number when the value was not measured.
    """

    if text == "not_measured":
        return -1.0
    return float(text)


def saved_model_seconds(metrics_file: str, model_name: str) -> tuple:
    """Keep the neighbor and model times already written for a reused model.

    The metrics file is replaced at the end of the run. Reused predictions were
    not timed again, so their earlier durations are copied forward.

    Args:
        metrics_file (str): Existing metrics YAML path.
        model_name (str): Model whose durations should be copied.

    Returns:
        tuple: Neighbor seconds and model seconds. Both are negative when the file has no measured value.
    """

    path = Path(metrics_file)
    if not path.is_file():
        return -1.0, -1.0
    neighbor_seconds = -1.0
    model_seconds = -1.0
    active = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("- model_name:") or line.startswith("model_name:"):
            active = line.split(":", 1)[1].strip() == model_name
            continue
        if not active:
            continue
        if line.startswith("neighbor_seconds:"):
            neighbor_seconds = parse_saved_seconds(line.split(":", 1)[1].strip())
        elif line.startswith("model_seconds:"):
            model_seconds = parse_saved_seconds(line.split(":", 1)[1].strip())
    return neighbor_seconds, model_seconds


def parquet_ready(path: str) -> bool:
    """Return whether a Parquet file from an earlier run is present.

    Args:
        path (str): File written by this project.

    Returns:
        bool: True when the file exists and is not empty.
    """

    file_path = Path(path)
    return file_path.is_file() and file_path.stat().st_size > 0


def restore_load(ratings_path: str, movies_path: str) -> LoadResult:
    """Rebuild load counts from tables already on disk.

    Args:
        ratings_path (str): Joined ratings table.
        movies_path (str): Movie catalog table.

    Returns:
        LoadResult: Paths, vector width, and counts.
    """

    app_config = settings.config
    spark = open_spark()
    ratings = read_table(spark, ratings_path)
    movies = read_table(spark, movies_path)
    columns = app_config.columns
    rating_max = ratings.agg(F.max(F.col(columns.movie_id))).first()[0]
    catalog_max = movies.agg(F.max(F.col(columns.movie_id))).first()[0]
    return LoadResult(
        ratings_path=ratings_path,
        movies_path=movies_path,
        movie_index_size=int(max(rating_max, catalog_max)) + 1,
        rating_count=int(ratings.count()),
        user_count=int(ratings.select(columns.user_id).distinct().count()),
        movie_count=int(movies.select(columns.movie_id).distinct().count()),
    )


def restore_split(train_path: str, test_path: str) -> SplitResult:
    """Rebuild split counts from tables already on disk.

    Args:
        train_path (str): Training table.
        test_path (str): Held-out table.

    Returns:
        SplitResult: Paths and row counts.
    """

    spark = open_spark()
    return SplitResult(
        train_path=train_path,
        test_path=test_path,
        train_count=int(read_table(spark, train_path).count()),
        test_count=int(read_table(spark, test_path).count()),
    )


class RatingExperiment(BaseExperiment):
    """Compares the paper baseline with the two demographic Spark models.

    Instance attributes:
        name (str): Experiment name, inherited from BaseExperiment.
        loader (BaseLoader): MovieLens loader.
        splitter (BaseSplitter): Per-user splitter.
        candidates (BaseCandidateBuilder): Shared candidate builder.
        recommenders (tuple): Paper SVD, demographic ALS, and demographic LSH.
        evaluator (BaseEvaluator): Ranking and error evaluator.
        writer (BaseMetricsWriter): YAML writer.
    """

    def __init__(
        self,
        name: str,
        loader: BaseLoader,
        splitter: BaseSplitter,
        candidates: BaseCandidateBuilder,
        recommenders: tuple,
        evaluator: BaseEvaluator,
        writer: BaseMetricsWriter,
    ) -> None:
        """Store the collaborators.

        Args:
            name (str): Experiment name.
            loader (BaseLoader): MovieLens loader.
            splitter (BaseSplitter): Per-user splitter.
            candidates (BaseCandidateBuilder): Shared candidate builder.
            recommenders (tuple): Models in the order they should run.
            evaluator (BaseEvaluator): Metric calculator.
            writer (BaseMetricsWriter): Metrics file writer.
        """

        super().__init__(name)
        self.loader = loader
        self.splitter = splitter
        self.candidates = candidates
        self.recommenders = recommenders
        self.evaluator = evaluator
        self.writer = writer

    def run(self, request: ExperimentRequest) -> ExperimentResult:
        """Load MovieLens 1M, fit every model, and write the metrics file.

        Existing load, split, candidate, and prediction files under the working
        directory are reused. Delete a file to force that step to run again.

        Args:
            request (ExperimentRequest): Metrics file path.

        Returns:
            ExperimentResult: Metrics path and reports.

        Raises:
            RuntimeError: When config is missing.
        """

        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before the experiment.")
        working = Path(app_config.data.working_dir)
        ratings_path = (working / "ratings.parquet").as_posix()
        movies_path = (working / "movies.parquet").as_posix()
        train_path = (working / "train.parquet").as_posix()
        test_path = (working / "test.parquet").as_posix()
        candidate_path = (working / "candidates.parquet").as_posix()
        if parquet_ready(ratings_path) and parquet_ready(movies_path):
            loaded = restore_load(ratings_path, movies_path)
            print("Reusing joined ratings:", loaded.rating_count)
        else:
            loaded = self.loader.run(LoadRequest(output_path=ratings_path, movies_output_path=movies_path))
            print("Loaded ratings:", loaded.rating_count, "users:", loaded.user_count)
        if parquet_ready(train_path) and parquet_ready(test_path):
            split = restore_split(train_path, test_path)
            print("Reusing split. Train:", split.train_count, "test:", split.test_count)
        else:
            split = self.splitter.run(SplitRequest(ratings_path=loaded.ratings_path, train_path=train_path, test_path=test_path))
            print("Split train:", split.train_count, "test:", split.test_count)
        if parquet_ready(candidate_path):
            spark = open_spark()
            candidate_count = int(read_table(spark, candidate_path).count())
            print("Reusing candidates:", candidate_count)
        else:
            built = self.candidates.run(
                CandidateRequest(
                    train_path=split.train_path,
                    test_path=split.test_path,
                    movies_path=loaded.movies_path,
                    output_path=candidate_path,
                )
            )
            print("Candidates:", built.candidate_count)
        reports = []
        for recommender in self.recommenders:
            if not isinstance(recommender, BaseRecommender):
                raise RuntimeError("Experiment recommenders must use the base recommender type.")
            test_output = (working / recommender.name / "test_predictions.parquet").as_posix()
            candidate_output = (working / recommender.name / "candidate_predictions.parquet").as_posix()
            if parquet_ready(test_output) and parquet_ready(candidate_output):
                print("Reusing predictions", recommender.name)
                neighbor_seconds, model_seconds = saved_model_seconds(request.metrics_file, recommender.name)
                predicted = RecommendResult(
                    model_name=recommender.name,
                    test_predictions_path=test_output,
                    candidate_predictions_path=candidate_output,
                    neighbor_seconds=neighbor_seconds,
                    model_seconds=model_seconds,
                )
            else:
                print("Fitting", recommender.name)
                predicted = recommender.run(
                    RecommendRequest(
                        train_path=split.train_path,
                        test_path=split.test_path,
                        candidate_path=candidate_path,
                        movie_index_size=loaded.movie_index_size,
                        test_output_path=test_output,
                        candidate_output_path=candidate_output,
                    )
                )
            report = replace(
                self.evaluator.run(
                    EvaluateRequest(
                        model_name=predicted.model_name,
                        test_path=split.test_path,
                        candidate_path=candidate_path,
                        test_predictions_path=predicted.test_predictions_path,
                        candidate_predictions_path=predicted.candidate_predictions_path,
                    )
                ),
                neighbor_seconds=predicted.neighbor_seconds,
                model_seconds=predicted.model_seconds,
            )
            reports.append(report)
            print(
                report.model_name,
                "neighbor_seconds",
                round(report.neighbor_seconds, 3),
                "model_seconds",
                round(report.model_seconds, 3),
                "precision",
                round(report.precision, 4),
                "recall",
                round(report.recall, 4),
                "f1",
                round(report.f1, 4),
                "diversity",
                round(report.diversity, 4),
                "rmse",
                round(report.rmse, 4),
                "mae",
                round(report.mae, 4),
            )
        written = self.writer.run(MetricsWriteRequest(destination=request.metrics_file, reports=tuple(reports)))
        return ExperimentResult(metrics_file=written.metrics_file, reports=tuple(reports))
