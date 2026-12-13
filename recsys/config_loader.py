"""Load YAML and environment values into the frozen config.

This module is imported by recsys.main and recsys.speed_main. It is not run directly.
"""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

import recsys.settings as settings
from recsys.contracts import BaseConfigLoader
from recsys.records import (
    AlsSettings,
    AppConfig,
    ColumnNames,
    ConfigLoadRequest,
    DataSettings,
    DemographicSettings,
    DownloadSettings,
    EvaluationSettings,
    LshSettings,
    ModelNames,
    SparkSettings,
    SplitSettings,
    SpeedSettings,
    SvdSettings,
)


def project_root_from_here() -> Path:
    """Return the repository root that contains this package.

    Returns:
        Path: Directory that contains recsys/, config/, and the environment file.
    """

    return Path(__file__).resolve().parents[1]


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


class ConfigLoader(BaseConfigLoader):
    """Reads config.yml and .env once.

    Instance attributes:
        name (str): Name of this loader, inherited from BaseConfigLoader.
        _document (object): Parsed YAML mapping, kept on the loader while run executes.
    """

    def _store_document(self, path: Path) -> None:
        """Parse the YAML file onto this loader.

        Args:
            path (Path): Absolute path of the config file.

        Raises:
            ValueError: When the file does not contain a mapping.
        """

        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if not isinstance(loaded, dict):
            raise ValueError("Config file must contain a mapping.")
        self._document = loaded

    def _field(self, section: str, key: str) -> object:
        """Read one required YAML value.

        Args:
            section (str): Top-level section name.
            key (str): Field name inside that section.

        Returns:
            object: The stored value.

        Raises:
            ValueError: When the section or field is missing.
        """

        document = getattr(self, "_document", None)
        if not isinstance(document, dict):
            raise ValueError("Config file must contain a mapping.")
        mapping = document.get(section)
        if not isinstance(mapping, dict) or key not in mapping:
            raise ValueError("Missing config field: " + section + "." + key)
        return mapping[key]

    def _text(self, section: str, key: str) -> str:
        """Read a required string.

        Args:
            section (str): Top-level section name.
            key (str): Field name inside that section.

        Returns:
            str: Stored text.
        """

        return str(self._field(section, key))

    def _int(self, section: str, key: str) -> int:
        """Read a required integer.

        Args:
            section (str): Top-level section name.
            key (str): Field name inside that section.

        Returns:
            int: Stored integer.
        """

        return int(self._field(section, key))

    def _float(self, section: str, key: str) -> float:
        """Read a required float.

        Args:
            section (str): Top-level section name.
            key (str): Field name inside that section.

        Returns:
            float: Stored number.
        """

        return float(self._field(section, key))

    def _bool(self, section: str, key: str) -> bool:
        """Read a required boolean.

        Args:
            section (str): Top-level section name.
            key (str): Field name inside that section.

        Returns:
            bool: Stored boolean.

        Raises:
            ValueError: When the field is not a boolean.
        """

        value = self._field(section, key)
        if not isinstance(value, bool):
            raise ValueError("Missing config field: " + section + "." + key)
        return value

    def _int_tuple(self, section: str, key: str) -> tuple:
        """Read a required list of integers.

        Args:
            section (str): Top-level section name.
            key (str): Field name inside that section.

        Returns:
            tuple: Stored integers, in file order.

        Raises:
            ValueError: When the field is missing, empty, or not a list.
        """

        value = self._field(section, key)
        if not isinstance(value, list) or not value:
            raise ValueError("Missing config field: " + section + "." + key)
        return tuple(int(item) for item in value)

    def _str_tuple(self, section: str, key: str) -> tuple:
        """Read a required list of strings.

        Args:
            section (str): Top-level section name.
            key (str): Field name inside that section.

        Returns:
            tuple: Stored strings, in file order.

        Raises:
            ValueError: When the field is missing, empty, or not a list.
        """

        value = self._field(section, key)
        if not isinstance(value, list) or not value:
            raise ValueError("Missing config field: " + section + "." + key)
        return tuple(str(item) for item in value)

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
        env_path = project_root / request.env_file_name
        load_dotenv(env_path)
        master = os.environ.get("SPARK_MASTER")
        driver_memory = os.environ.get("SPARK_DRIVER_MEMORY")
        if not master or not driver_memory:
            raise RuntimeError(
                "SPARK_MASTER and SPARK_DRIVER_MEMORY must be set. Copy .env.example to .env."
            )
        config_path = project_root / "config" / request.config_file_name
        self._store_document(config_path)
        sample_sizes = self._int_tuple("speed", "sample_sizes")
        if any(size <= 0 for size in sample_sizes):
            raise ValueError("speed.sample_sizes must be positive.")
        loaded = AppConfig(
            project_root=project_root.as_posix(),
            spark=SparkSettings(
                app_name=self._text("spark", "app_name"),
                master=master,
                driver_memory=driver_memory,
                shuffle_partitions=self._int("spark", "shuffle_partitions"),
                log_level=self._text("spark", "log_level"),
                local_dir=resolve_under_root(project_root, self._text("spark", "local_dir")),
            ),
            data=DataSettings(
                ratings_file=resolve_under_root(project_root, self._text("data", "ratings_file")),
                users_file=resolve_under_root(project_root, self._text("data", "users_file")),
                movies_file=resolve_under_root(project_root, self._text("data", "movies_file")),
                working_dir=resolve_under_root(project_root, self._text("data", "working_dir")),
                metrics_file=resolve_under_root(project_root, self._text("data", "metrics_file")),
                file_encoding=self._text("data", "file_encoding"),
                field_separator=self._text("data", "field_separator"),
                ratings_field_count=self._int("data", "ratings_field_count"),
                users_field_count=self._int("data", "users_field_count"),
                movies_field_count=self._int("data", "movies_field_count"),
            ),
            split=SplitSettings(
                train_ratio=self._float("split", "train_ratio"),
                seed=self._int("split", "seed"),
            ),
            evaluation=EvaluationSettings(
                top_n=self._int("evaluation", "top_n"),
                relevant_threshold=self._float("evaluation", "relevant_threshold"),
                negative_sample_count=self._int("evaluation", "negative_sample_count"),
                rating_min=self._float("evaluation", "rating_min"),
                rating_max=self._float("evaluation", "rating_max"),
            ),
            als=AlsSettings(
                rank=self._int("als", "rank"),
                reg_param=self._float("als", "reg_param"),
                max_iter=self._int("als", "max_iter"),
            ),
            lsh=LshSettings(
                num_hash_tables=self._int("lsh", "num_hash_tables"),
                projections_per_table=self._int("lsh", "projections_per_table"),
                target_bucket_size=self._int("lsh", "target_bucket_size"),
                max_bucket_multiple=self._int("lsh", "max_bucket_multiple"),
                width_shrink_limit=self._int("lsh", "width_shrink_limit"),
                neighbor_count=self._int("lsh", "neighbor_count"),
                demographic_weight=self._float("lsh", "demographic_weight"),
            ),
            svd=SvdSettings(
                n_factors=self._int("svd", "n_factors"),
                n_epochs=self._int("svd", "n_epochs"),
                learning_rate=self._float("svd", "learning_rate"),
                regularization=self._float("svd", "regularization"),
                blend=self._float("svd", "blend"),
                neighbor_count=self._int("svd", "neighbor_count"),
            ),
            demographics=DemographicSettings(
                age_min=self._int("demographics", "age_min"),
                age_max=self._int("demographics", "age_max"),
                occupation_count=self._int("demographics", "occupation_count"),
                female_label=self._text("demographics", "female_label"),
                male_label=self._text("demographics", "male_label"),
                zip_regions=self._str_tuple("demographics", "zip_regions"),
            ),
            models=ModelNames(
                svd_name=self._text("models", "svd_name"),
                als_name=self._text("models", "als_name"),
                lsh_name=self._text("models", "lsh_name"),
            ),
            columns=ColumnNames(
                user_id=self._text("columns", "user_id"),
                movie_id=self._text("columns", "movie_id"),
                rating=self._text("columns", "rating"),
                timestamp=self._text("columns", "timestamp"),
                gender=self._text("columns", "gender"),
                age=self._text("columns", "age"),
                occupation=self._text("columns", "occupation"),
                zip_code=self._text("columns", "zip_code"),
                zip_region=self._text("columns", "zip_region"),
                predicted_rating=self._text("columns", "predicted_rating"),
                is_relevant=self._text("columns", "is_relevant"),
                features=self._text("columns", "features"),
                distance=self._text("columns", "distance"),
                neighbor_id=self._text("columns", "neighbor_id"),
                user_mean=self._text("columns", "user_mean"),
                title=self._text("columns", "title"),
                genres=self._text("columns", "genres"),
                value=self._text("columns", "value"),
            ),
            speed=SpeedSettings(
                ratings_file=resolve_under_root(project_root, self._text("speed", "ratings_file")),
                output_file=resolve_under_root(project_root, self._text("speed", "output_file")),
                source_user_column=self._text("speed", "source_user_column"),
                source_movie_column=self._text("speed", "source_movie_column"),
                source_rating_column=self._text("speed", "source_rating_column"),
                source_timestamp_column=self._text("speed", "source_timestamp_column"),
                order_column=self._text("speed", "order_column"),
                sample_sizes=sample_sizes,
                include_all_users=self._bool("speed", "include_all_users"),
                seed=self._int("speed", "seed"),
                neighbor_count=self._int("speed", "neighbor_count"),
                exact_time_limit_seconds=self._int("speed", "exact_time_limit_seconds"),
                exact_batch_size=self._int("speed", "exact_batch_size"),
                exact_jobs=self._int("speed", "exact_jobs"),
                max_result_size=self._text("speed", "max_result_size"),
                shuffle_partitions=self._int("speed", "shuffle_partitions"),
                rating_max=self._float("speed", "rating_max"),
                distance_metric=self._text("speed", "distance_metric"),
                exact_algorithm=self._text("speed", "exact_algorithm"),
                exact_method_name=self._text("speed", "exact_method_name"),
                lsh_method_name=self._text("speed", "lsh_method_name"),
                finished_status=self._text("speed", "finished_status"),
                unfinished_status=self._text("speed", "unfinished_status"),
                time_limit_note=self._text("speed", "time_limit_note"),
                vector_note=self._text("speed", "vector_note"),
                timer_note=self._text("speed", "timer_note"),
            ),
            download=DownloadSettings(
                auto_download=self._bool("download", "auto_download"),
                movielens_1m_url=self._text("download", "movielens_1m_url"),
                movielens_32m_url=self._text("download", "movielens_32m_url"),
                timeout_seconds=self._int("download", "timeout_seconds"),
                user_agent=self._text("download", "user_agent"),
            ),
        )
        settings.config = loaded
        return loaded
