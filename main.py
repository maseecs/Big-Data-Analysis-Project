"""Run the MovieLens 1M rating experiment.

Run from the project root with the virtual environment inside code:

    code\\.venv\\Scripts\\python -m code.main

The python command on PATH may be an older Anaconda install. Use the virtual
environment created with Python 3.11.
"""

import sys

from code.src.candidate_builder import SharedCandidateBuilder
from code.src.config_loader import ConfigLoader
from code.src.demographic_als import DemographicAlsRecommender
from code.src.demographic_lsh import DemographicLshRecommender
from code.src.demographic_svd import DemographicSvdRecommender
from code.src.metrics_writer import YamlMetricsWriter
from code.src.movielens_loader import MovieLensLoader
from code.src.per_user_splitter import PerUserSplitter
from code.src.ranking_evaluator import RankingEvaluator
from code.src.rating_experiment import RatingExperiment
from code.src.records import ConfigLoadRequest, ExperimentRequest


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
