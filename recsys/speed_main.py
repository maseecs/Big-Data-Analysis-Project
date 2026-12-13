"""Time exact neighbor search against in-memory bucketed random projection on MovieLens 32M.

Run from the project root:

    .venv\\Scripts\\python -m recsys.speed_main

This does not refit the MovieLens 1M rating models. The python command on PATH
may be an older Anaconda install. Use the virtual environment created with Python 3.11.
"""

import sys

from recsys.config_loader import ConfigLoader
from recsys.dataset_fetcher import BaseDatasetFetcher
from recsys.dataset_fetcher import GroupLensFetcher
from recsys.dataset_fetcher import archive_directory
from recsys.neighbor_speed import NeighborSpeedBenchmark
from recsys.records import ConfigLoadRequest
from recsys.records import FetchRequest
from recsys.records import SpeedBenchmarkRequest


def main() -> None:
    """Load config, time the neighbor searches, and print the YAML path.

    Raises:
        RuntimeError: When the interpreter is older than Python 3.9.
    """

    if sys.version_info < (3, 9):
        raise RuntimeError("Python 3.9 or newer is required. Use the project virtual environment.")
    app_config = ConfigLoader("config_loader").run(
        ConfigLoadRequest(env_file_name=".env", config_file_name="config.yml")
    )
    fetcher: BaseDatasetFetcher = GroupLensFetcher("movielens_32m_fetcher")
    fetcher.run(
        FetchRequest(
            zip_url=app_config.download.movielens_32m_url,
            extract_dir=archive_directory(app_config.speed.ratings_file),
            required_files=(app_config.speed.ratings_file,),
            auto_download=app_config.download.auto_download,
            timeout_seconds=app_config.download.timeout_seconds,
            user_agent=app_config.download.user_agent,
        )
    )
    result = NeighborSpeedBenchmark("neighbor_speed_benchmark").run(
        SpeedBenchmarkRequest(output_file=app_config.speed.output_file)
    )
    print(result.output_file)


if __name__ == "__main__":
    main()
