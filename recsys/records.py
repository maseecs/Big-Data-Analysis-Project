"""Dataclasses carried across the rating experiment and the neighbor-speed benchmark.

This module is imported by the experiment. It is not run directly.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SparkSettings:
    """Spark process settings resolved at startup.

    Fields:
        app_name (str): Name shown for the Spark application.
        master (str): Spark master URL, taken from the environment.
        driver_memory (str): Driver memory, taken from the environment.
        shuffle_partitions (int): Shuffle partition count for local runs.
        log_level (str): Spark log level.
        local_dir (str): Absolute directory for Spark scratch files.
    """

    app_name: str
    master: str
    driver_memory: str
    shuffle_partitions: int
    log_level: str
    local_dir: str


@dataclass(frozen=True)
class DataSettings:
    """Input and output locations.

    Fields:
        ratings_file (str): Absolute path to ratings.dat.
        users_file (str): Absolute path to users.dat.
        movies_file (str): Absolute path to movies.dat.
        working_dir (str): Absolute directory for intermediate tables.
        metrics_file (str): Absolute path of the metrics YAML file.
        file_encoding (str): Text encoding of the MovieLens files.
        field_separator (str): Field separator inside each MovieLens line.
        ratings_field_count (int): Number of fields in a ratings line.
        users_field_count (int): Number of fields in a users line.
        movies_field_count (int): Number of fields in a movies line.
    """

    ratings_file: str
    users_file: str
    movies_file: str
    working_dir: str
    metrics_file: str
    file_encoding: str
    field_separator: str
    ratings_field_count: int
    users_field_count: int
    movies_field_count: int


@dataclass(frozen=True)
class DownloadSettings:
    """Automatic GroupLens downloads.

    Fields:
        auto_download (bool): Download a missing dataset before the run that needs it.
        movielens_1m_url (str): Zip URL for MovieLens 1M.
        movielens_32m_url (str): Zip URL for MovieLens 32M.
        timeout_seconds (int): Seconds to wait for the next chunk of a download.
        user_agent (str): User-Agent header sent with the download request.
    """

    auto_download: bool
    movielens_1m_url: str
    movielens_32m_url: str
    timeout_seconds: int
    user_agent: str


@dataclass(frozen=True)
class SplitSettings:
    """Per-user train and test split.

    Fields:
        train_ratio (float): Fraction of each user's ratings kept for training.
        seed (int): Seed for the stable hash order.
    """

    train_ratio: float
    seed: int


@dataclass(frozen=True)
class EvaluationSettings:
    """Shared ranking and rating-error settings.

    Fields:
        top_n (int): Number of recommended movies per user.
        relevant_threshold (float): A test rating at or above this value is relevant.
        negative_sample_count (int): Unseen movies added to each user's candidate list.
        rating_min (float): Lowest allowed predicted rating.
        rating_max (float): Highest allowed predicted rating.
    """

    top_n: int
    relevant_threshold: float
    negative_sample_count: int
    rating_min: float
    rating_max: float


@dataclass(frozen=True)
class AlsSettings:
    """Spark ALS hyperparameters.

    Fields:
        rank (int): Number of latent factors.
        reg_param (float): L2 regularization.
        max_iter (int): Alternating iterations.
    """

    rank: int
    reg_param: float
    max_iter: int


@dataclass(frozen=True)
class LshSettings:
    """In-memory bucketed random-projection settings.

    Fields:
        num_hash_tables (int): Independent hash tables. A neighbor can come from any table.
        projections_per_table (int): Random projections packed into one bucket key.
        target_bucket_size (int): Desired number of users in one bucket.
        max_bucket_multiple (int): Largest allowed bucket, as a multiple of the target size.
        width_shrink_limit (int): How many times the bucket width may be halved to split a crowded bucket.
        neighbor_count (int): Neighbors kept for each user.
        demographic_weight (float): Scale applied to demographic features before normalization.
    """

    num_hash_tables: int
    projections_per_table: int
    target_bucket_size: int
    max_bucket_multiple: int
    width_shrink_limit: int
    neighbor_count: int
    demographic_weight: float


@dataclass(frozen=True)
class SpeedSettings:
    """Neighbor-search timing settings for MovieLens 32M.

    Fields:
        ratings_file (str): Absolute path of the 32M ratings CSV.
        output_file (str): Absolute path of the speed YAML file.
        source_user_column (str): User column name in the CSV header.
        source_movie_column (str): Movie column name in the CSV header.
        source_rating_column (str): Rating column name in the CSV header.
        source_timestamp_column (str): Timestamp column name in the CSV header.
        order_column (str): Temporary column used to order the user sample.
        sample_sizes (tuple): User counts to time, in run order.
        include_all_users (bool): Also time every user in the ratings file.
        seed (int): Seed for the user sample and the LSH projection.
        neighbor_count (int): Neighbors kept for each user.
        exact_time_limit_seconds (int): Stop exact search after this many seconds and mark it unfinished.
        exact_batch_size (int): Users scored together by exact search so the time limit can stop the run.
        exact_jobs (int): Worker count for exact search. Negative one uses every core.
        max_result_size (str): Spark driver result limit for collecting the sample.
        shuffle_partitions (int): Shuffle partitions used while the ratings file is read.
        rating_max (float): Rating scale used before L2 normalization.
        distance_metric (str): Exact-search distance. The bucket search ranks the same Euclidean distance.
        exact_algorithm (str): scikit-learn neighbor algorithm. Brute force is the exact search.
        exact_method_name (str): Name written for exact nearest neighbors.
        lsh_method_name (str): Name written for bucketed random projection.
        finished_status (str): Status text when a search returns neighbors for every sampled user.
        unfinished_status (str): Status text when a search is stopped or fails.
        time_limit_note (str): Note written when a search is stopped for time.
        vector_note (str): Description of the shared user vector.
        timer_note (str): Description of what the clock includes.
    """

    ratings_file: str
    output_file: str
    source_user_column: str
    source_movie_column: str
    source_rating_column: str
    source_timestamp_column: str
    order_column: str
    sample_sizes: tuple
    include_all_users: bool
    seed: int
    neighbor_count: int
    exact_time_limit_seconds: int
    exact_batch_size: int
    exact_jobs: int
    max_result_size: str
    shuffle_partitions: int
    rating_max: float
    distance_metric: str
    exact_algorithm: str
    exact_method_name: str
    lsh_method_name: str
    finished_status: str
    unfinished_status: str
    time_limit_note: str
    vector_note: str
    timer_note: str


@dataclass(frozen=True)
class SvdSettings:
    """Paper baseline SVD and demographic neighbor settings.

    Fields:
        n_factors (int): Number of latent factors.
        n_epochs (int): Training passes over the ratings.
        learning_rate (float): FunkSVD learning rate.
        regularization (float): FunkSVD regularization.
        blend (float): Weight on the SVD rating. The rest goes to the neighbor mean.
        neighbor_count (int): Demographic neighbors used for each user.
    """

    n_factors: int
    n_epochs: int
    learning_rate: float
    regularization: float
    blend: float
    neighbor_count: int


@dataclass(frozen=True)
class DemographicSettings:
    """How user fields become numeric features.

    Fields:
        age_min (int): Lowest MovieLens age-group code.
        age_max (int): Highest MovieLens age-group code.
        occupation_count (int): Number of occupation codes, starting at zero.
        female_label (str): Gender code stored for female users.
        male_label (str): Gender code stored for male users.
        zip_regions (tuple): Allowed first-character zip regions, including the fallback.
    """

    age_min: int
    age_max: int
    occupation_count: int
    female_label: str
    male_label: str
    zip_regions: tuple


@dataclass(frozen=True)
class ModelNames:
    """Stable names written into the metrics file.

    Fields:
        svd_name (str): Name of the paper KNN plus SVD baseline.
        als_name (str): Name of demographic-enhanced ALS.
        lsh_name (str): Name of demographic-enhanced user-user LSH.
    """

    svd_name: str
    als_name: str
    lsh_name: str


@dataclass(frozen=True)
class ColumnNames:
    """Column names shared by the Spark tables and the metrics code.

    Fields:
        user_id (str): User identifier column.
        movie_id (str): Movie identifier column.
        rating (str): Observed rating column.
        timestamp (str): Rating timestamp column.
        gender (str): Gender column.
        age (str): Age-group column.
        occupation (str): Occupation column.
        zip_code (str): Zip code column.
        zip_region (str): First-character zip region column.
        predicted_rating (str): Model prediction column.
        is_relevant (str): Whether a candidate movie is relevant.
        features (str): User vector column used by LSH.
        distance (str): Neighbor distance column.
        neighbor_id (str): Neighbor user identifier column.
        user_mean (str): User's mean training rating column.
        title (str): Movie title column.
        genres (str): Movie genre column.
        value (str): Raw text line column while files are parsed.
    """

    user_id: str
    movie_id: str
    rating: str
    timestamp: str
    gender: str
    age: str
    occupation: str
    zip_code: str
    zip_region: str
    predicted_rating: str
    is_relevant: str
    features: str
    distance: str
    neighbor_id: str
    user_mean: str
    title: str
    genres: str
    value: str


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration for one process.

    Fields:
        project_root (str): Absolute project root used to resolve relative paths.
        spark (SparkSettings): Spark process settings.
        data (DataSettings): File locations and the MovieLens text format.
        split (SplitSettings): Train and test split settings.
        evaluation (EvaluationSettings): Metric settings.
        als (AlsSettings): ALS hyperparameters.
        lsh (LshSettings): LSH hyperparameters.
        svd (SvdSettings): SVD and demographic KNN hyperparameters.
        demographics (DemographicSettings): Demographic encoding settings.
        models (ModelNames): Model names.
        columns (ColumnNames): Shared column names.
        speed (SpeedSettings): MovieLens 32M neighbor-search timing settings.
        download (DownloadSettings): GroupLens zip URLs and the automatic-download switch.
    """

    project_root: str
    spark: SparkSettings
    data: DataSettings
    split: SplitSettings
    evaluation: EvaluationSettings
    als: AlsSettings
    lsh: LshSettings
    svd: SvdSettings
    demographics: DemographicSettings
    models: ModelNames
    columns: ColumnNames
    speed: SpeedSettings
    download: DownloadSettings


@dataclass(frozen=True)
class ConfigLoadRequest:
    """Request to load configuration.

    Fields:
        env_file_name (str): File name of the environment file in the project root.
        config_file_name (str): File name of the YAML config under config/.
    """

    env_file_name: str
    config_file_name: str


@dataclass(frozen=True)
class FetchRequest:
    """One dataset zip to place on disk when its files are missing.

    Fields:
        zip_url (str): Address of the zip archive.
        extract_dir (str): Directory that receives the unpacked archive.
        required_files (tuple): Absolute paths that must exist after unpacking.
        auto_download (bool): Download when a required file is missing.
        timeout_seconds (int): Seconds to wait for the next chunk of the download.
        user_agent (str): User-Agent header sent with the download request.
    """

    zip_url: str
    extract_dir: str
    required_files: tuple
    auto_download: bool
    timeout_seconds: int
    user_agent: str


@dataclass(frozen=True)
class FetchResult:
    """Outcome of checking or downloading one dataset.

    Fields:
        downloaded (bool): True when this call downloaded and unpacked the zip.
        extract_dir (str): Directory that holds the unpacked archive.
    """

    downloaded: bool
    extract_dir: str


@dataclass(frozen=True)
class LoadRequest:
    """Request to read MovieLens and write a joined ratings table.

    Fields:
        output_path (str): Parquet directory for joined ratings.
        movies_output_path (str): Parquet directory for the movie catalog.
    """

    output_path: str
    movies_output_path: str


@dataclass(frozen=True)
class LoadResult:
    """Paths and sizes after loading.

    Fields:
        ratings_path (str): Joined ratings table.
        movies_path (str): Movie catalog table.
        movie_index_size (int): One past the largest movie id, used as a vector width.
        rating_count (int): Number of joined ratings.
        user_count (int): Number of distinct users.
        movie_count (int): Number of distinct movies in the catalog.
    """

    ratings_path: str
    movies_path: str
    movie_index_size: int
    rating_count: int
    user_count: int
    movie_count: int


@dataclass(frozen=True)
class SplitRequest:
    """Request to split a ratings table per user.

    Fields:
        ratings_path (str): Joined ratings table.
        train_path (str): Output path for training ratings.
        test_path (str): Output path for held-out ratings.
    """

    ratings_path: str
    train_path: str
    test_path: str


@dataclass(frozen=True)
class SplitResult:
    """Train and test tables.

    Fields:
        train_path (str): Training ratings.
        test_path (str): Held-out ratings.
        train_count (int): Training row count.
        test_count (int): Held-out row count.
    """

    train_path: str
    test_path: str
    train_count: int
    test_count: int


@dataclass(frozen=True)
class CandidateRequest:
    """Request to build one candidate list per user.

    Fields:
        train_path (str): Training ratings.
        test_path (str): Held-out ratings.
        movies_path (str): Movie catalog.
        output_path (str): Candidate table path.
    """

    train_path: str
    test_path: str
    movies_path: str
    output_path: str


@dataclass(frozen=True)
class CandidateResult:
    """Shared candidate lists.

    Fields:
        candidate_path (str): One row per user and candidate movie.
        candidate_count (int): Number of candidate rows.
    """

    candidate_path: str
    candidate_count: int


@dataclass(frozen=True)
class RecommendRequest:
    """Inputs shared by every rating model.

    Fields:
        train_path (str): Training ratings.
        test_path (str): Held-out ratings that need a prediction.
        candidate_path (str): Candidate movies that need a prediction.
        movie_index_size (int): Vector width for movie ids.
        test_output_path (str): Where test predictions are written.
        candidate_output_path (str): Where candidate predictions are written.
    """

    train_path: str
    test_path: str
    candidate_path: str
    movie_index_size: int
    test_output_path: str
    candidate_output_path: str


@dataclass(frozen=True)
class RecommendResult:
    """Prediction tables for one model.

    Fields:
        model_name (str): Name copied into the metrics file.
        test_predictions_path (str): Predictions for held-out ratings.
        candidate_predictions_path (str): Predictions for candidate movies.
        neighbor_seconds (float): Seconds spent finding neighbors. Negative when this model does not search neighbors or the time was not measured.
        model_seconds (float): Seconds for the full fit and prediction. Negative when a saved prediction file was reused.
    """

    model_name: str
    test_predictions_path: str
    candidate_predictions_path: str
    neighbor_seconds: float = -1.0
    model_seconds: float = -1.0


@dataclass(frozen=True)
class EvaluateRequest:
    """Files required to score one model.

    Fields:
        model_name (str): Model name to store on the report.
        test_path (str): Held-out ratings with observed scores.
        candidate_path (str): Candidate movies and relevance flags.
        test_predictions_path (str): Predictions aligned with the held-out ratings.
        candidate_predictions_path (str): Predictions aligned with the candidate movies.
    """

    model_name: str
    test_path: str
    candidate_path: str
    test_predictions_path: str
    candidate_predictions_path: str


@dataclass(frozen=True)
class RatingError:
    """Rating error on held-out pairs.

    Fields:
        rmse (float): Root mean squared error.
        mae (float): Mean absolute error.
        test_count (int): Number of scored ratings.
    """

    rmse: float
    mae: float
    test_count: int


@dataclass(frozen=True)
class RankingScore:
    """Mean ranking metrics for one model.

    Fields:
        precision (float): Mean precision at the configured list length.
        recall (float): Mean recall at the configured list length.
        f1 (float): Mean F1 at the configured list length.
        diversity (float): Unique recommended movies divided by users times list length.
        ranked_user_count (int): Users who received a recommendation list.
        relevant_user_count (int): Users included in the precision, recall, and F1 means.
    """

    precision: float
    recall: float
    f1: float
    diversity: float
    ranked_user_count: int
    relevant_user_count: int


@dataclass(frozen=True)
class MetricReport:
    """Scores for one model.

    Fields:
        model_name (str): Model that produced these scores.
        precision (float): Mean precision at the configured list length.
        recall (float): Mean recall at the configured list length.
        f1 (float): Mean F1 at the configured list length.
        diversity (float): Unique recommended movies divided by users times list length.
        rmse (float): Root mean squared error on held-out ratings.
        mae (float): Mean absolute error on held-out ratings.
        ranked_user_count (int): Users who received a recommendation list.
        relevant_user_count (int): Users included in the precision, recall, and F1 means.
        test_count (int): Held-out ratings included in RMSE and MAE.
        neighbor_seconds (float): Seconds spent finding neighbors. Negative when this model does not search neighbors or the time was not measured.
        model_seconds (float): Seconds for the full fit and prediction. Negative when a saved prediction file was reused.
    """

    model_name: str
    precision: float
    recall: float
    f1: float
    diversity: float
    rmse: float
    mae: float
    ranked_user_count: int
    relevant_user_count: int
    test_count: int
    neighbor_seconds: float = -1.0
    model_seconds: float = -1.0


@dataclass(frozen=True)
class MetricsWriteRequest:
    """Reports to store.

    Fields:
        destination (str): YAML file path.
        reports (tuple): One MetricReport per model.
    """

    destination: str
    reports: tuple


@dataclass(frozen=True)
class MetricsWriteResult:
    """Confirmation that the metrics file exists.

    Fields:
        metrics_file (str): Written YAML path.
        model_count (int): Number of reports written.
    """

    metrics_file: str
    model_count: int


@dataclass(frozen=True)
class ExperimentRequest:
    """Request for the full three-model run.

    Fields:
        metrics_file (str): Where the comparison YAML is written.
    """

    metrics_file: str


@dataclass(frozen=True)
class ExperimentResult:
    """Finished comparison.

    Fields:
        metrics_file (str): Written YAML path.
        reports (tuple): One MetricReport per model, in run order.
    """

    metrics_file: str
    reports: tuple


@dataclass(frozen=True)
class SpeedReportHeader:
    """Settings copied into the neighbor-speed YAML file.

    Fields:
        ratings_file (str): Ratings CSV path written in the report, relative to the project when the file is inside it.
        seed (int): Sample and LSH seed.
        neighbor_count (int): Neighbors requested for each user.
        num_hash_tables (int): Number of LSH hash tables.
        projections_per_table (int): Projections packed into one bucket key.
        target_bucket_size (int): Desired users per bucket.
        exact_time_limit_seconds (int): Exact-search time limit.
        rating_max (float): Rating scale used before normalization.
        vector_note (str): Description of the shared user vector.
        timer_note (str): Description of what the clock includes.
    """

    ratings_file: str
    seed: int
    neighbor_count: int
    num_hash_tables: int
    projections_per_table: int
    target_bucket_size: int
    exact_time_limit_seconds: int
    rating_max: float
    vector_note: str
    timer_note: str


@dataclass(frozen=True)
class SpeedRow:
    """One timed neighbor search.

    Fields:
        user_count (int): Users in the sample.
        method_name (str): exact_knn or bucket_lsh.
        seconds (float): Seconds spent building vectors and finding neighbors.
        status (str): finished or did_not_finish.
        neighbor_edge_count (int): Neighbor pairs materialized before the search stopped.
        movie_count (int): Distinct movies in the sample, which is the vector width.
        note (str): Empty when the search finishes. Otherwise why it stopped.
        neighbor_recall (float): Fraction of exact neighbors also returned by the bucket search. Negative when it was not measured.
        bucket_width (float): Bucket width used by the bucket search. Negative for the exact search.
    """

    user_count: int
    method_name: str
    seconds: float
    status: str
    neighbor_edge_count: int
    movie_count: int
    note: str
    neighbor_recall: float = -1.0
    bucket_width: float = -1.0


@dataclass(frozen=True)
class SpeedBenchmarkRequest:
    """Request for the neighbor-speed benchmark.

    Fields:
        output_file (str): Where the speed YAML is written.
    """

    output_file: str


@dataclass(frozen=True)
class SpeedBenchmarkResult:
    """Finished neighbor-speed benchmark.

    Fields:
        output_file (str): Written YAML path.
        rows (tuple): One SpeedRow per sample size and method.
    """

    output_file: str
    rows: tuple
