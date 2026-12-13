"""Time exact neighbor search against bucketed random projection.

This module is imported by recsys.speed_main. It is not run directly.
MovieLens 32M has no user file, so this benchmark does not score ratings.
Spark reads the ratings file. The neighbor searches themselves run in memory.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

import recsys.settings as settings
from recsys.bucket_search import search_buckets
from recsys.bucket_search import shared_neighbor_fraction
from recsys.contracts import BaseNeighborBenchmark
from recsys.records import ColumnNames
from recsys.records import LshSettings
from recsys.records import SpeedBenchmarkRequest
from recsys.records import SpeedBenchmarkResult
from recsys.records import SpeedReportHeader
from recsys.records import SpeedRow
from recsys.records import SpeedSettings
from recsys.spark_runtime import open_spark


class SampledRatings:
    """Rating rows for one nested user sample.

    Instance attributes:
        user_order (np.ndarray): Sampled user ids. Earlier positions are the smaller samples.
        user_ids (np.ndarray): User id of each rating row.
        movie_ids (np.ndarray): Movie id of each rating row.
        ratings (np.ndarray): Observed rating of each row.
    """

    def __init__(self, user_order: np.ndarray, user_ids: np.ndarray, movie_ids: np.ndarray, ratings: np.ndarray) -> None:
        """Store the sampled rating columns.

        Args:
            user_order (np.ndarray): Sampled user ids in sample order.
            user_ids (np.ndarray): User id of each rating row.
            movie_ids (np.ndarray): Movie id of each rating row.
            ratings (np.ndarray): Observed rating of each row.
        """

        self.user_order = user_order
        self.user_ids = user_ids
        self.movie_ids = movie_ids
        self.ratings = ratings


class UserVectorMatrix:
    """L2-normalized sparse rating vectors for one sample.

    Instance attributes:
        user_ids (np.ndarray): User id of each matrix row.
        matrix (csr_matrix): One normalized rating vector per row.
        movie_count (int): Vector width. Movies are reindexed inside the sample.
    """

    def __init__(self, user_ids: np.ndarray, matrix: csr_matrix, movie_count: int) -> None:
        """Store the vectors.

        Args:
            user_ids (np.ndarray): User id of each matrix row.
            matrix (csr_matrix): One normalized rating vector per row.
            movie_count (int): Vector width.
        """

        self.user_ids = user_ids
        self.matrix = matrix
        self.movie_count = movie_count


def yaml_string(value: str) -> str:
    """Quote one string for the speed YAML file.

    Args:
        value (str): Text that may contain spaces or punctuation.

    Returns:
        str: Double-quoted YAML scalar.
    """

    cleaned = value.replace("\\", "\\\\").replace('"', '\\"')
    cleaned = cleaned.replace("\r", " ").replace("\n", " ")
    return '"' + cleaned + '"'


def describe_error(error: Exception) -> str:
    """Flatten an exception message for one YAML line.

    Args:
        error (Exception): Failure raised by a search.

    Returns:
        str: Single-line message, at most 300 characters.
    """

    text = " ".join(str(error).split())
    if "not enough space on the disk" in text.lower():
        return "Spark ran out of disk space while writing the LSH shuffle."
    if len(text) > 300:
        return text[:300]
    return text


def format_optional_number(value: float, digits: str) -> str:
    """Format a measurement that may be absent.

    Args:
        value (float): Number to write. Negative means it was not measured.
        digits (str): Format specifier used for a measured number.

    Returns:
        str: not_measured, or the formatted number.
    """

    if value < 0.0:
        return "not_measured"
    return format(value, digits)


def report_path(absolute_path: str, project_root: str) -> str:
    """Return a project-relative path when the file is inside the project.

    Args:
        absolute_path (str): File path stored in config.
        project_root (str): Repository root.

    Returns:
        str: Relative path with forward slashes, or the absolute path when the file is outside the project.
    """

    path = Path(absolute_path).resolve()
    root = Path(project_root).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError:
        return path.as_posix()
    return relative.as_posix()


def write_speed_report(destination: str, header: SpeedReportHeader, rows: tuple) -> str:
    """Write the neighbor-speed YAML file.

    The file is replaced on every call so a later sample does not lose earlier rows
    if the process stops.

    Args:
        destination (str): YAML path.
        header (SpeedReportHeader): Settings for this run.
        rows (tuple): SpeedRow values collected so far.

    Returns:
        str: Absolute path that was written.
    """

    lines = [
        "ratings_file: " + yaml_string(header.ratings_file),
        "seed: " + str(header.seed),
        "neighbor_count: " + str(header.neighbor_count),
        "num_hash_tables: " + str(header.num_hash_tables),
        "projections_per_table: " + str(header.projections_per_table),
        "target_bucket_size: " + str(header.target_bucket_size),
        "exact_time_limit_seconds: " + str(header.exact_time_limit_seconds),
        "rating_max: " + format(header.rating_max, ".1f"),
        "vector_note: " + yaml_string(header.vector_note),
        "timer_note: " + yaml_string(header.timer_note),
        "rows:",
    ]
    for row in rows:
        lines.extend(
            [
                "  - user_count: " + str(row.user_count),
                "    method_name: " + yaml_string(row.method_name),
                "    seconds: " + format(row.seconds, ".3f"),
                "    status: " + yaml_string(row.status),
                "    neighbor_edge_count: " + str(row.neighbor_edge_count),
                "    movie_count: " + str(row.movie_count),
                "    neighbor_recall: " + format_optional_number(row.neighbor_recall, ".6f"),
                "    bucket_width: " + format_optional_number(row.bucket_width, ".6f"),
                "    note: " + yaml_string(row.note),
            ]
        )
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.as_posix()


def slice_sample(sample: SampledRatings, user_count: int) -> SampledRatings:
    """Keep the first users in the fixed sample and their ratings.

    Args:
        sample (SampledRatings): Largest sample loaded from the ratings file.
        user_count (int): How many leading users to keep.

    Returns:
        SampledRatings: Ratings that belong to those users.

    Raises:
        RuntimeError: When one of the selected users has no ratings.
    """

    chosen = sample.user_order[:user_count]
    mask = np.isin(sample.user_ids, chosen)
    sliced = SampledRatings(
        user_order=chosen,
        user_ids=sample.user_ids[mask],
        movie_ids=sample.movie_ids[mask],
        ratings=sample.ratings[mask],
    )
    present = int(np.unique(sliced.user_ids).shape[0])
    if present != int(chosen.shape[0]):
        raise RuntimeError("Sampled user is missing ratings.")
    return sliced


def build_user_matrix(sample: SampledRatings, rating_max: float) -> UserVectorMatrix:
    """Build one L2-normalized sparse rating vector per user.

    Movie ids are reindexed to the movies that appear in this sample, so the
    vector is not a dense catalog-sized array.

    Args:
        sample (SampledRatings): Ratings for the users being timed.
        rating_max (float): Positive rating scale. Ratings are divided by this before normalization.

    Returns:
        UserVectorMatrix: Normalized vectors in sample order.

    Raises:
        ValueError: When the rating scale is zero or the sample is empty.
    """

    if rating_max == 0.0:
        raise ValueError("rating_max must not be zero.")
    user_order = sample.user_order
    if int(user_order.shape[0]) == 0:
        raise ValueError("The user sample is empty.")
    positions = pd.Series(np.arange(user_order.shape[0], dtype=np.int32), index=user_order)
    row_index = positions.loc[sample.user_ids].to_numpy(dtype=np.int32, copy=False)
    unique_movies = np.unique(sample.movie_ids)
    movie_positions = pd.Series(np.arange(unique_movies.shape[0], dtype=np.int32), index=unique_movies)
    column_index = movie_positions.loc[sample.movie_ids].to_numpy(dtype=np.int32, copy=False)
    values = np.asarray(sample.ratings, dtype=np.float64) / float(rating_max)
    width = int(unique_movies.shape[0])
    matrix = csr_matrix((values, (row_index, column_index)), shape=(int(user_order.shape[0]), width))
    matrix.sum_duplicates()
    normalized = normalize(matrix, norm="l2", axis=1)
    return UserVectorMatrix(user_ids=user_order, matrix=normalized, movie_count=width)


def missing_sample_row(speed: SpeedSettings, user_count: int, method_name: str, available: int) -> SpeedRow:
    """Record a sample size the ratings file cannot supply.

    Args:
        speed (SpeedSettings): Status text from config.
        user_count (int): Requested user count.
        method_name (str): Search name.
        available (int): Users that were actually available.

    Returns:
        SpeedRow: Unfinished row with zero seconds.
    """

    return SpeedRow(
        user_count=user_count,
        method_name=method_name,
        seconds=0.0,
        status=speed.unfinished_status,
        neighbor_edge_count=0,
        movie_count=0,
        note="only " + str(available) + " users are in the sampled ratings",
    )


class ExactTiming:
    """Exact-search timing plus the neighbor row numbers when the search finishes.

    Instance attributes:
        row (SpeedRow): Timing row written to the YAML file.
        neighbor_index (np.ndarray): Neighbor row numbers when every user was searched. None otherwise.
    """

    def __init__(self, row: SpeedRow, neighbor_index: np.ndarray) -> None:
        """Store the timing row and, when present, the exact neighbors.

        Args:
            row (SpeedRow): Timing row written to the YAML file.
            neighbor_index (np.ndarray): Neighbor row numbers, or None when the search did not finish.
        """

        self.row = row
        self.neighbor_index = neighbor_index


def store_exact_neighbors(indices: np.ndarray, start: int, neighbor_slots: np.ndarray) -> None:
    """Copy non-self neighbors from one exact-search batch into the result array.

    Args:
        indices (np.ndarray): Neighbor row numbers from scikit-learn, including the query itself.
        start (int): First user row covered by this batch.
        neighbor_slots (np.ndarray): Destination array updated in place.

    Returns:
        None: The destination array is updated in place.
    """

    query_index = np.arange(start, start + indices.shape[0]).reshape(-1, 1)
    kept = np.where(indices == query_index, -1, indices)
    for offset in range(kept.shape[0]):
        chosen = kept[offset]
        chosen = chosen[chosen >= 0][: neighbor_slots.shape[1]]
        neighbor_slots[start + offset, : int(chosen.shape[0])] = chosen


def time_exact_search(sample: SampledRatings, speed: SpeedSettings) -> ExactTiming:
    """Time brute-force nearest neighbors on the normalized rating vectors.

    Queries run in batches. When the time limit is reached, later batches are not
    started and the row is marked unfinished. Neighbor row numbers are returned
    only when every user is searched, so recall is not computed from a partial scan.

    Args:
        sample (SampledRatings): Ratings for one user count.
        speed (SpeedSettings): Neighbor count, metric, batch size, and time limit.

    Returns:
        ExactTiming: The timing row and the exact neighbor indexes when the search finishes.

    Raises:
        TypeError: When the nearest-neighbor call is used incorrectly.
        AttributeError: When an expected library attribute is missing.
        ValueError: When the vectors cannot be built.
        NameError: When a name used by the search is missing.
    """

    started = time.perf_counter()
    movie_count = 0
    try:
        vectors = build_user_matrix(sample, speed.rating_max)
        movie_count = vectors.movie_count
        user_count = int(vectors.user_ids.shape[0])
        neighbor_total = min(speed.neighbor_count + 1, user_count)
        model = NearestNeighbors(
            n_neighbors=neighbor_total,
            algorithm=speed.exact_algorithm,
            metric=speed.distance_metric,
            n_jobs=speed.exact_jobs,
        )
        model.fit(vectors.matrix)
        edges = 0
        completed = 0
        neighbor_slots = np.full((user_count, speed.neighbor_count), -1, dtype=np.int32)
        for start in range(0, user_count, speed.exact_batch_size):
            if time.perf_counter() - started >= float(speed.exact_time_limit_seconds):
                break
            end = min(start + speed.exact_batch_size, user_count)
            _distances, indices = model.kneighbors(vectors.matrix[start:end], return_distance=True)
            query_index = np.arange(start, end).reshape(-1, 1)
            edges += int(np.sum(indices != query_index))
            store_exact_neighbors(indices, start, neighbor_slots)
            completed = end
        elapsed = time.perf_counter() - started
        if completed >= user_count:
            status = speed.finished_status
            note = ""
            neighbor_index = neighbor_slots
        else:
            status = speed.unfinished_status
            note = speed.time_limit_note
            neighbor_index = None
        return ExactTiming(
            SpeedRow(
                user_count=user_count,
                method_name=speed.exact_method_name,
                seconds=elapsed,
                status=status,
                neighbor_edge_count=edges,
                movie_count=movie_count,
                note=note,
            ),
            neighbor_index,
        )
    except (TypeError, AttributeError, ValueError, NameError):
        raise
    except Exception as error:
        elapsed = time.perf_counter() - started
        return ExactTiming(
            SpeedRow(
                user_count=int(sample.user_order.shape[0]),
                method_name=speed.exact_method_name,
                seconds=elapsed,
                status=speed.unfinished_status,
                neighbor_edge_count=0,
                movie_count=movie_count,
                note=describe_error(error),
            ),
            None,
        )


def time_bucket_search(sample: SampledRatings, speed: SpeedSettings, lsh: LshSettings, exact_index: np.ndarray) -> SpeedRow:
    """Time bucketed random projection on the same vectors as exact search.

    Args:
        sample (SampledRatings): Ratings for one user count.
        speed (SpeedSettings): Neighbor count and the name written for this search.
        lsh (LshSettings): Hash-table settings shared with the rating model.
        exact_index (np.ndarray): Exact neighbor row numbers. None when the exact search did not finish.

    Returns:
        SpeedRow: Elapsed seconds, status, edge count, recall, and the bucket width.

    Raises:
        TypeError: When the search call is used incorrectly.
        AttributeError: When an expected library attribute is missing.
        ValueError: When the vectors cannot be built.
        NameError: When a name used by the search is missing.
    """

    started = time.perf_counter()
    movie_count = 0
    try:
        vectors = build_user_matrix(sample, speed.rating_max)
        movie_count = vectors.movie_count
        found = search_buckets(
            vectors.matrix,
            lsh.num_hash_tables,
            lsh.projections_per_table,
            lsh.target_bucket_size,
            lsh.max_bucket_multiple,
            lsh.width_shrink_limit,
            speed.neighbor_count,
            speed.seed,
        )
        elapsed = time.perf_counter() - started
        recall = -1.0
        if exact_index is not None:
            recall = shared_neighbor_fraction(exact_index, found.neighbor_index)
        return SpeedRow(
            user_count=int(vectors.user_ids.shape[0]),
            method_name=speed.lsh_method_name,
            seconds=elapsed,
            status=speed.finished_status,
            neighbor_edge_count=found.edge_count,
            movie_count=movie_count,
            note="",
            neighbor_recall=recall,
            bucket_width=found.bucket_width,
        )
    except (TypeError, AttributeError, ValueError, NameError):
        raise
    except Exception as error:
        elapsed = time.perf_counter() - started
        return SpeedRow(
            user_count=int(sample.user_order.shape[0]),
            method_name=speed.lsh_method_name,
            seconds=elapsed,
            status=speed.unfinished_status,
            neighbor_edge_count=0,
            movie_count=movie_count,
            note=describe_error(error),
        )


def collect_sampled_ratings(spark: SparkSession, speed: SpeedSettings, columns: ColumnNames) -> SampledRatings:
    """Read the 32M ratings file and keep users in one hash order.

    Smaller sample sizes are prefixes of this order. When every user is requested,
    the ratings table is kept whole instead of joining a user list.

    Args:
        spark (SparkSession): Running session.
        speed (SpeedSettings): Ratings path, seed, and sample sizes.
        columns (ColumnNames): Output column names for user, movie, and rating.

    Returns:
        SampledRatings: Ratings for the largest sample, with users in hash order.

    Raises:
        RuntimeError: When the ratings file has no users.
    """

    raw = spark.read.option("header", True).csv(speed.ratings_file)
    ratings = raw.select(
        F.col(speed.source_user_column).cast("int").alias(columns.user_id),
        F.col(speed.source_movie_column).cast("int").alias(columns.movie_id),
        F.col(speed.source_rating_column).cast("double").alias(columns.rating),
    ).where(
        F.col(columns.user_id).isNotNull()
        & F.col(columns.movie_id).isNotNull()
        & F.col(columns.rating).isNotNull()
    )
    ordered = (
        ratings.select(columns.user_id)
        .distinct()
        .withColumn(speed.order_column, F.xxhash64(F.col(columns.user_id), F.lit(int(speed.seed))))
        .orderBy(F.col(speed.order_column).asc(), F.col(columns.user_id).asc())
    )
    if not speed.include_all_users:
        ordered = ordered.limit(max(int(size) for size in speed.sample_sizes))
    ordered_rows = ordered.select(columns.user_id).collect()
    if not ordered_rows:
        raise RuntimeError("The ratings file has no users.")
    user_order = np.asarray([int(row[columns.user_id]) for row in ordered_rows], dtype=np.int64)
    if speed.include_all_users:
        frame = ratings.select(columns.user_id, columns.movie_id, columns.rating).toPandas()
    else:
        chosen = spark.createDataFrame([(int(user_id),) for user_id in user_order.tolist()], [columns.user_id])
        frame = (
            ratings.join(F.broadcast(chosen), columns.user_id, "inner")
            .select(columns.user_id, columns.movie_id, columns.rating)
            .toPandas()
        )
    return SampledRatings(
        user_order=user_order,
        user_ids=frame[columns.user_id].to_numpy(dtype=np.int64, copy=False),
        movie_ids=frame[columns.movie_id].to_numpy(dtype=np.int64, copy=False),
        ratings=frame[columns.rating].to_numpy(dtype=np.float64, copy=False),
    )


def prepare_spark(spark: SparkSession, speed: SpeedSettings) -> None:
    """Apply the speed-test shuffle and Arrow settings to the running session.

    The driver result limit is set when the session is created, because Spark
    refuses to change it later.

    Args:
        spark (SparkSession): Session created by the shared runtime.
        speed (SpeedSettings): Shuffle settings for reading the ratings file.

    Returns:
        None: The session configuration is updated in place.
    """

    spark.conf.set("spark.sql.shuffle.partitions", str(speed.shuffle_partitions))
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    spark.conf.set("spark.sql.execution.arrow.pyspark.fallback.enabled", "true")


def print_row(row: SpeedRow) -> None:
    """Print one finished timing row.

    Args:
        row (SpeedRow): Row that was just measured.

    Returns:
        None: The print is the side effect.
    """

    print(
        row.method_name,
        row.user_count,
        row.status,
        format(row.seconds, ".3f"),
        row.neighbor_edge_count,
        format_optional_number(row.neighbor_recall, ".3f"),
        format_optional_number(row.bucket_width, ".6f"),
        flush=True,
    )


class NeighborSpeedBenchmark(BaseNeighborBenchmark):
    """Compares exact sparse nearest neighbors with bucketed random projection.

    Instance attributes:
        name (str): Benchmark name, inherited from BaseNeighborBenchmark.
    """

    def run(self, request: SpeedBenchmarkRequest) -> SpeedBenchmarkResult:
        """Sample rating vectors and time both searches at each configured size.

        Args:
            request (SpeedBenchmarkRequest): Destination of the speed YAML file.

        Returns:
            SpeedBenchmarkResult: Path and the written rows.

        Raises:
            RuntimeError: When config is missing, the ratings file is missing, or a setting is invalid.
        """

        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before the speed benchmark.")
        speed = app_config.speed
        if not Path(speed.ratings_file).is_file():
            raise RuntimeError("Ratings file not found: " + speed.ratings_file)
        if speed.rating_max == 0.0:
            raise RuntimeError("speed.rating_max must not be zero.")
        if speed.neighbor_count < 1:
            raise RuntimeError("speed.neighbor_count must be at least 1.")
        lsh = app_config.lsh
        if speed.exact_batch_size < 1:
            raise RuntimeError("speed.exact_batch_size must be at least 1.")
        if speed.exact_time_limit_seconds < 1:
            raise RuntimeError("The exact-search time limit must be at least 1 second.")
        if lsh.num_hash_tables < 1 or lsh.projections_per_table < 1 or lsh.target_bucket_size < 1:
            raise RuntimeError("LSH hash tables, projections, and target_bucket_size must be at least 1.")
        if not request.output_file:
            raise RuntimeError("The speed output file is empty.")
        spark = open_spark()
        prepare_spark(spark, speed)
        print("reading ratings", speed.ratings_file, flush=True)
        sample = collect_sampled_ratings(spark, speed, app_config.columns)
        print(
            "sampled users",
            int(sample.user_order.shape[0]),
            "rating rows",
            int(sample.ratings.shape[0]),
            flush=True,
        )
        header = SpeedReportHeader(
            ratings_file=report_path(speed.ratings_file, app_config.project_root),
            seed=speed.seed,
            neighbor_count=speed.neighbor_count,
            num_hash_tables=lsh.num_hash_tables,
            projections_per_table=lsh.projections_per_table,
            target_bucket_size=lsh.target_bucket_size,
            exact_time_limit_seconds=speed.exact_time_limit_seconds,
            rating_max=speed.rating_max,
            vector_note=speed.vector_note,
            timer_note=speed.timer_note,
        )
        rows = []
        available = int(sample.user_order.shape[0])
        requested_sizes = [int(size) for size in speed.sample_sizes]
        if speed.include_all_users and available not in requested_sizes:
            requested_sizes.append(available)
        for requested in requested_sizes:
            if requested > available:
                exact_row = missing_sample_row(speed, requested, speed.exact_method_name, available)
                lsh_row = missing_sample_row(speed, requested, speed.lsh_method_name, available)
                rows.append(exact_row)
                print_row(exact_row)
                rows.append(lsh_row)
                print_row(lsh_row)
                write_speed_report(request.output_file, header, tuple(rows))
                continue
            sliced = slice_sample(sample, requested)
            exact_timing = time_exact_search(sliced, speed)
            rows.append(exact_timing.row)
            print_row(exact_timing.row)
            write_speed_report(request.output_file, header, tuple(rows))
            lsh_row = time_bucket_search(sliced, speed, lsh, exact_timing.neighbor_index)
            rows.append(lsh_row)
            print_row(lsh_row)
            write_speed_report(request.output_file, header, tuple(rows))
        return SpeedBenchmarkResult(output_file=request.output_file, rows=tuple(rows))
