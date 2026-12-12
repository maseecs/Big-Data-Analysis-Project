"""Start the shared local Spark session.

This module is imported by the Spark services. It is not run directly.
"""

import os
import shutil
import sys
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

import code.src.settings as settings


def open_spark() -> SparkSession:
    """Return the process Spark session, creating it on the first call.

    Driver memory is applied through PYSPARK_SUBMIT_ARGS before the JVM starts.
    The driver result limit comes from the speed settings and must be set before
    the session exists. Later calls return the same session.

    Returns:
        SparkSession: Local session configured from the frozen config.

    Raises:
        RuntimeError: When config has not been initialized.
    """

    app_config = settings.config
    if app_config is None:
        raise RuntimeError("Config must be initialized before Spark starts.")
    Path(app_config.spark.local_dir).mkdir(parents=True, exist_ok=True)
    Path(app_config.data.working_dir).mkdir(parents=True, exist_ok=True)
    os.environ["PYSPARK_SUBMIT_ARGS"] = "--driver-memory " + app_config.spark.driver_memory + " pyspark-shell"
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    project_root = app_config.project_root
    current_python_path = os.environ.get("PYTHONPATH", "")
    if project_root not in current_python_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = project_root + os.pathsep + current_python_path
    spark = (
        SparkSession.builder.appName(app_config.spark.app_name)
        .master(app_config.spark.master)
        .config("spark.sql.shuffle.partitions", str(app_config.spark.shuffle_partitions))
        .config("spark.local.dir", app_config.spark.local_dir)
        .config("spark.driver.maxResultSize", app_config.speed.max_result_size)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.executorEnv.PYTHONPATH", os.environ.get("PYTHONPATH", project_root))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(app_config.spark.log_level)
    return spark


def write_table(frame: DataFrame, path: str) -> None:
    """Write one Parquet file through pandas.

    Spark still builds the rows. The file itself is written by pyarrow because
    Spark's writer calls winutils.exe, which is not installed on this Windows machine.

    Args:
        frame (DataFrame): Rows to store.
        path (str): Destination Parquet file.
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_dir():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    frame.toPandas().to_parquet(destination, index=False)


def read_table(spark: SparkSession, path: str) -> DataFrame:
    """Read a Parquet directory written by this project.

    Args:
        spark (SparkSession): Active session.
        path (str): Parquet directory.

    Returns:
        DataFrame: Stored rows.
    """

    return spark.read.parquet(path)
