"""Time exact neighbor search against in-memory bucketed random projection on MovieLens 32M.

Run from the project root with the virtual environment inside code:

    code\\.venv\\Scripts\\python -m code.speed_main

This does not refit the MovieLens 1M rating models. The python command on PATH
may be an older Anaconda install. Use the virtual environment created with Python 3.11.
"""

import sys

from code.src.config_loader import ConfigLoader
from code.src.neighbor_speed import NeighborSpeedBenchmark
from code.src.records import ConfigLoadRequest
from code.src.records import SpeedBenchmarkRequest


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
    result = NeighborSpeedBenchmark("neighbor_speed_benchmark").run(
        SpeedBenchmarkRequest(output_file=app_config.speed.output_file)
    )
    print(result.output_file)


if __name__ == "__main__":
    main()
