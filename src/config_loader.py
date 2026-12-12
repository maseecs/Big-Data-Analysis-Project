"""Load YAML and environment values into the frozen config.

This module is imported by code.main and code.speed_main. It is not run directly.
"""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

import code.src.settings as settings
from code.src.contracts import BaseConfigLoader
from code.src.records import (
    AlsSettings,
    AppConfig,
    ColumnNames,
    ConfigLoadRequest,
    DataSettings,
    DemographicSettings,
    EvaluationSettings,
    LshSettings,
    ModelNames,
    SparkSettings,
    SplitSettings,
    SpeedSettings,
    SvdSettings,
)


def project_root_from_here() -> Path:
    """Return the repository root that contains the code package.

    Returns:
        Path: Directory that contains code/ and the environment file.
    """

    return Path(__file__).resolve().parents[2]


def resolve_under_root(project_root: Path, relative_path: str) -> str:
    """Resolve a config path against the project root.

    Args:
        project_root (Path): Repository root.
        relative_path (str): Absolute path or path relative to the repository root.

    Returns:
        str: Absolute path with Spark-friendly separators.
    """

    path = Path(relative_path)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve().as_posix()


def require_text(mapping: dict, key: str) -> str:
    """Read a required string from one YAML section.

    Args:
        mapping (dict): One YAML mapping. This helper is private to loading.
        key (str): Field name.

    Returns:
        str: Stored text.

    Raises:
        ValueError: When the field is missing.
    """

    if key not in mapping:
        raise ValueError("Missing config field: " + key)
    return str(mapping[key])


def require_int(mapping: dict, key: str) -> int:
    """Read a required integer from one YAML section.

    Args:
        mapping (dict): One YAML mapping.
        key (str): Field name.

    Returns:
        int: Stored integer.

    Raises:
        ValueError: When the field is missing.
    """

    if key not in mapping:
        raise ValueError("Missing config field: " + key)
    return int(mapping[key])


def require_float(mapping: dict, key: str) -> float:
    """Read a required float from one YAML section.

    Args:
        mapping (dict): One YAML mapping.
        key (str): Field name.

    Returns:
        float: Stored number.

    Raises:
        ValueError: When the field is missing.
    """

    if key not in mapping:
        raise ValueError("Missing config field: " + key)
    return float(mapping[key])


def require_bool(mapping: dict, key: str) -> bool:
    """Read a required boolean from one YAML section.

    Args:
        mapping (dict): One YAML mapping.
        key (str): Field name.

    Returns:
        bool: Stored boolean.

    Raises:
        ValueError: When the field is missing or not a boolean.
    """

    if key not in mapping or not isinstance(mapping[key], bool):
        raise ValueError("Missing config field: " + key)
    return bool(mapping[key])


def require_int_tuple(mapping: dict, key: str) -> tuple:
    """Read a required list of integers from one YAML section.

    Args:
        mapping (dict): One YAML mapping.
        key (str): Field name.

    Returns:
        tuple: Stored integers, in file order.

    Raises:
        ValueError: When the field is missing, empty, or not a list.
    """

    value = mapping.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError("Missing config field: " + key)
    return tuple(int(item) for item in value)


def require_section(document: dict, key: str) -> dict:
    """Read a required mapping section.

    Args:
        document (dict): Parsed YAML document.
        key (str): Section name.

    Returns:
        dict: The section.

    Raises:
        ValueError: When the section is missing or not a mapping.
    """

    section = document.get(key)
    if not isinstance(section, dict):
        raise ValueError("Missing config section: " + key)
    return section


class ConfigLoader(BaseConfigLoader):
    """Reads config.yml and .env once.

    Instance attributes:
        name (str): Name of this loader, inherited from BaseConfigLoader.
    """

    def run(self, request: ConfigLoadRequest) -> AppConfig:
        """Load YAML and environment values and assign the global config.

        A second call raises, because the process is allowed one config object.

        Args:
            request (ConfigLoadRequest): Names of the env and YAML files.

        Returns:
            AppConfig: The frozen config now stored as settings.config.

        Raises:
            RuntimeError: When config was already set, or an environment variable is missing.
            ValueError: When a YAML section or field is missing.
        """

        if settings.config is not None:
            raise RuntimeError("Config is already initialized.")
        project_root = project_root_from_here()
        code_dir = Path(__file__).resolve().parents[1]
        env_path = code_dir / request.env_file_name
        load_dotenv(env_path)
        master = os.environ.get("SPARK_MASTER")
        driver_memory = os.environ.get("SPARK_DRIVER_MEMORY")
        if not master or not driver_memory:
            raise RuntimeError(
                "SPARK_MASTER and SPARK_DRIVER_MEMORY must be set. Copy code/.env.example to code/.env."
            )
        config_path = project_root / "code" / "config" / request.config_file_name
        with config_path.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
        if not isinstance(document, dict):
            raise ValueError("Config file must contain a mapping.")
        spark_section = require_section(document, "spark")
        data_section = require_section(document, "data")
        split_section = require_section(document, "split")
        evaluation_section = require_section(document, "evaluation")
        als_section = require_section(document, "als")
        lsh_section = require_section(document, "lsh")
        svd_section = require_section(document, "svd")
        demographic_section = require_section(document, "demographics")
        model_section = require_section(document, "models")
        column_section = require_section(document, "columns")
        speed_section = require_section(document, "speed")
        sample_sizes = require_int_tuple(speed_section, "sample_sizes")
        if any(size <= 0 for size in sample_sizes):
            raise ValueError("speed.sample_sizes must be positive.")
        regions = demographic_section.get("zip_regions")
        if not isinstance(regions, list) or not regions:
            raise ValueError("demographics.zip_regions must be a non-empty list.")
        loaded = AppConfig(
            project_root=project_root.as_posix(),
            spark=SparkSettings(
                app_name=require_text(spark_section, "app_name"),
                master=master,
                driver_memory=driver_memory,
                shuffle_partitions=require_int(spark_section, "shuffle_partitions"),
                log_level=require_text(spark_section, "log_level"),
                local_dir=resolve_under_root(project_root, require_text(spark_section, "local_dir")),
            ),
            data=DataSettings(
                ratings_file=resolve_under_root(project_root, require_text(data_section, "ratings_file")),
                users_file=resolve_under_root(project_root, require_text(data_section, "users_file")),
                movies_file=resolve_under_root(project_root, require_text(data_section, "movies_file")),
                working_dir=resolve_under_root(project_root, require_text(data_section, "working_dir")),
                metrics_file=resolve_under_root(project_root, require_text(data_section, "metrics_file")),
                file_encoding=require_text(data_section, "file_encoding"),
                field_separator=require_text(data_section, "field_separator"),
                ratings_field_count=require_int(data_section, "ratings_field_count"),
                users_field_count=require_int(data_section, "users_field_count"),
                movies_field_count=require_int(data_section, "movies_field_count"),
            ),
            split=SplitSettings(
                train_ratio=require_float(split_section, "train_ratio"),
                seed=require_int(split_section, "seed"),
            ),
            evaluation=EvaluationSettings(
                top_n=require_int(evaluation_section, "top_n"),
                relevant_threshold=require_float(evaluation_section, "relevant_threshold"),
                negative_sample_count=require_int(evaluation_section, "negative_sample_count"),
                rating_min=require_float(evaluation_section, "rating_min"),
                rating_max=require_float(evaluation_section, "rating_max"),
            ),
            als=AlsSettings(
                rank=require_int(als_section, "rank"),
                reg_param=require_float(als_section, "reg_param"),
                max_iter=require_int(als_section, "max_iter"),
            ),
            lsh=LshSettings(
                num_hash_tables=require_int(lsh_section, "num_hash_tables"),
                projections_per_table=require_int(lsh_section, "projections_per_table"),
                target_bucket_size=require_int(lsh_section, "target_bucket_size"),
                max_bucket_multiple=require_int(lsh_section, "max_bucket_multiple"),
                width_shrink_limit=require_int(lsh_section, "width_shrink_limit"),
                neighbor_count=require_int(lsh_section, "neighbor_count"),
                demographic_weight=require_float(lsh_section, "demographic_weight"),
            ),
            svd=SvdSettings(
                n_factors=require_int(svd_section, "n_factors"),
                n_epochs=require_int(svd_section, "n_epochs"),
                learning_rate=require_float(svd_section, "learning_rate"),
                regularization=require_float(svd_section, "regularization"),
                blend=require_float(svd_section, "blend"),
                neighbor_count=require_int(svd_section, "neighbor_count"),
            ),
            demographics=DemographicSettings(
                age_min=require_int(demographic_section, "age_min"),
                age_max=require_int(demographic_section, "age_max"),
                occupation_count=require_int(demographic_section, "occupation_count"),
                female_label=require_text(demographic_section, "female_label"),
                male_label=require_text(demographic_section, "male_label"),
                zip_regions=tuple(str(region) for region in regions),
            ),
            models=ModelNames(
                svd_name=require_text(model_section, "svd_name"),
                als_name=require_text(model_section, "als_name"),
                lsh_name=require_text(model_section, "lsh_name"),
            ),
            columns=ColumnNames(
                user_id=require_text(column_section, "user_id"),
                movie_id=require_text(column_section, "movie_id"),
                rating=require_text(column_section, "rating"),
                timestamp=require_text(column_section, "timestamp"),
                gender=require_text(column_section, "gender"),
                age=require_text(column_section, "age"),
                occupation=require_text(column_section, "occupation"),
                zip_code=require_text(column_section, "zip_code"),
                zip_region=require_text(column_section, "zip_region"),
                predicted_rating=require_text(column_section, "predicted_rating"),
                is_relevant=require_text(column_section, "is_relevant"),
                features=require_text(column_section, "features"),
                distance=require_text(column_section, "distance"),
                neighbor_id=require_text(column_section, "neighbor_id"),
                user_mean=require_text(column_section, "user_mean"),
                title=require_text(column_section, "title"),
                genres=require_text(column_section, "genres"),
                value=require_text(column_section, "value"),
            ),
            speed=SpeedSettings(
                ratings_file=resolve_under_root(project_root, require_text(speed_section, "ratings_file")),
                output_file=resolve_under_root(project_root, require_text(speed_section, "output_file")),
                source_user_column=require_text(speed_section, "source_user_column"),
                source_movie_column=require_text(speed_section, "source_movie_column"),
                source_rating_column=require_text(speed_section, "source_rating_column"),
                source_timestamp_column=require_text(speed_section, "source_timestamp_column"),
                order_column=require_text(speed_section, "order_column"),
                sample_sizes=sample_sizes,
                include_all_users=require_bool(speed_section, "include_all_users"),
                seed=require_int(speed_section, "seed"),
                neighbor_count=require_int(speed_section, "neighbor_count"),
                exact_time_limit_seconds=require_int(speed_section, "exact_time_limit_seconds"),
                exact_batch_size=require_int(speed_section, "exact_batch_size"),
                exact_jobs=require_int(speed_section, "exact_jobs"),
                max_result_size=require_text(speed_section, "max_result_size"),
                shuffle_partitions=require_int(speed_section, "shuffle_partitions"),
                rating_max=require_float(speed_section, "rating_max"),
                distance_metric=require_text(speed_section, "distance_metric"),
                exact_algorithm=require_text(speed_section, "exact_algorithm"),
                exact_method_name=require_text(speed_section, "exact_method_name"),
                lsh_method_name=require_text(speed_section, "lsh_method_name"),
                finished_status=require_text(speed_section, "finished_status"),
                unfinished_status=require_text(speed_section, "unfinished_status"),
                time_limit_note=require_text(speed_section, "time_limit_note"),
                vector_note=require_text(speed_section, "vector_note"),
                timer_note=require_text(speed_section, "timer_note"),
            ),
        )
        settings.config = loaded
        return loaded
