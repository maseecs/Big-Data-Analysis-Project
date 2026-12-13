"""Run the MovieLens 1M rating experiment.

Run from the project root:

    .venv\\Scripts\\python -m recsys.main

The python command on PATH may be an older Anaconda install. Use the virtual
environment created with Python 3.11.
"""

import sys

from recsys.candidate_builder import SharedCandidateBuilder
from recsys.config_loader import ConfigLoader
from recsys.dataset_fetcher import BaseDatasetFetcher
from recsys.dataset_fetcher import GroupLensFetcher
from recsys.dataset_fetcher import archive_directory
from recsys.demographic_als import DemographicAlsRecommender
from recsys.demographic_lsh import DemographicLshRecommender
from recsys.demographic_svd import DemographicSvdRecommender
from recsys.metrics_writer import YamlMetricsWriter
from recsys.movielens_loader import MovieLensLoader
from recsys.per_user_splitter import PerUserSplitter
from recsys.ranking_evaluator import RankingEvaluator
from recsys.rating_experiment import RatingExperiment
from recsys.records import ConfigLoadRequest, ExperimentRequest, FetchRequest


def main() -> None:
    """Load config, run the three models, and print the metrics path.

    Raises:
        RuntimeError: When the interpreter is older than Python 3.9.
    """

    if sys.version_info < (3, 9):
        raise RuntimeError("Python 3.9 or newer is required. Use the project virtual environment.")
    app_config = ConfigLoader("config_loader").run(
        ConfigLoadRequest(env_file_name=".env", config_file_name="config.yml")
    )
    fetcher: BaseDatasetFetcher = GroupLensFetcher("movielens_1m_fetcher")
    fetcher.run(
        FetchRequest(
            zip_url=app_config.download.movielens_1m_url,
            extract_dir=archive_directory(app_config.data.ratings_file),
            required_files=(
                app_config.data.ratings_file,
                app_config.data.users_file,
                app_config.data.movies_file,
            ),
            auto_download=app_config.download.auto_download,
            timeout_seconds=app_config.download.timeout_seconds,
            user_agent=app_config.download.user_agent,
        )
    )
    experiment = RatingExperiment(
        name="movielens_rating_experiment",
        loader=MovieLensLoader("movielens_loader"),
        splitter=PerUserSplitter("per_user_splitter"),
        candidates=SharedCandidateBuilder("shared_candidate_builder"),
        recommenders=(
            DemographicSvdRecommender(app_config.models.svd_name),
            DemographicAlsRecommender(app_config.models.als_name),
            DemographicLshRecommender(app_config.models.lsh_name),
        ),
        evaluator=RankingEvaluator("ranking_evaluator"),
        writer=YamlMetricsWriter("yaml_metrics_writer"),
    )
    result = experiment.run(ExperimentRequest(metrics_file=app_config.data.metrics_file))
    print(result.metrics_file)


if __name__ == "__main__":
    main()
