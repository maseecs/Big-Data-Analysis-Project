"""Demographic-enhanced user-user LSH.

This module is imported by the experiment. It is not run directly.
Each user is a normalized vector of training ratings plus demographic features.
In-memory bucketed random projection finds neighbors. A missing rating is the
distance-weighted mean of those neighbors' ratings for that movie.
"""

import time

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from scipy.sparse import csr_matrix

import code.src.settings as settings
from code.src.bucket_search import search_buckets
from code.src.contracts import BaseRecommender
from code.src.features import normalized_sparse_parts
from code.src.records import RecommendRequest
from code.src.records import RecommendResult
from code.src.spark_runtime import open_spark
from code.src.spark_runtime import read_table
from code.src.spark_runtime import write_table


def predict_from_neighbors(
    targets: DataFrame,
    neighbors: DataFrame,
    train: DataFrame,
    user_means: DataFrame,
    user_column: str,
    movie_column: str,
    rating_column: str,
    neighbor_column: str,
    distance_column: str,
    predicted_column: str,
    user_mean_column: str,
    global_mean: float,
    rating_min: float,
    rating_max: float,
) -> DataFrame:
    """Score target pairs from neighbor ratings.

    Args:
        targets (DataFrame): User and movie pairs to score.
        neighbors (DataFrame): User, neighbor, and distance.
        train (DataFrame): Training ratings.
        user_means (DataFrame): Mean training rating per user.
        user_column (str): User id column.
        movie_column (str): Movie id column.
        rating_column (str): Observed rating column.
        neighbor_column (str): Neighbor id column.
        distance_column (str): Distance column.
        predicted_column (str): Output prediction column.
        user_mean_column (str): User-mean column.
        global_mean (float): Fill-in when a user mean is missing.
        rating_min (float): Lowest allowed rating.
        rating_max (float): Highest allowed rating.

    Returns:
        DataFrame: User, movie, and clipped prediction.
    """

    weight_column = "neighbor_weight"
    edges = neighbors.select(
        F.col(user_column),
        F.col(neighbor_column),
        (F.lit(1.0) / (F.lit(1.0) + F.col(distance_column))).alias(weight_column),
    )
    train_ratings = train.select(
        F.col(user_column).alias(neighbor_column),
        F.col(movie_column),
        F.col(rating_column),
    )
    neighbor_ratings = edges.join(train_ratings, neighbor_column, "inner")
    target_keys = targets.select(F.col(user_column), F.col(movie_column)).dropDuplicates([user_column, movie_column])
    matched = neighbor_ratings.join(target_keys, [user_column, movie_column], "inner")
    aggregated = matched.groupBy(user_column, movie_column).agg(
        (F.sum(F.col(weight_column) * F.col(rating_column)) / F.sum(F.col(weight_column))).alias(predicted_column)
    )
    filled = target_keys.join(aggregated, [user_column, movie_column], "left").join(user_means, user_column, "left")
    prediction = F.coalesce(F.col(predicted_column), F.col(user_mean_column), F.lit(global_mean))
    clipped = F.least(F.lit(rating_max), F.greatest(F.lit(rating_min), prediction))
    return filled.select(F.col(user_column), F.col(movie_column), clipped.alias(predicted_column))


def user_matrix_from_profiles(frame: pd.DataFrame, movie_index_size: int, demographic_weight: float, rating_max: float) -> tuple:
    """Build one normalized demographic rating vector per training user.

    Args:
        frame (pd.DataFrame): One row per training rating. Demographic fields are repeated on each row.
        movie_index_size (int): Width reserved for movie ids.
        demographic_weight (float): Scale applied to demographic features before normalization.
        rating_max (float): Highest rating, used to scale movie entries.

    Returns:
        tuple: User ids, the sparse matrix, and the vector width.

    Raises:
        RuntimeError: When the profile table has no ratings.
    """

    app_config = settings.config
    if app_config is None:
        raise RuntimeError("Config must be initialized before LSH vectors are built.")
    columns = app_config.columns
    demo = app_config.demographics
    if frame.shape[0] == 0:
        raise RuntimeError("The training profiles are empty.")
    ordered = frame.sort_values(columns.user_id, kind="mergesort")
    user_values = ordered[columns.user_id].to_numpy()
    movie_values = ordered[columns.movie_id].to_numpy()
    rating_values = ordered[columns.rating].to_numpy()
    gender_values = ordered[columns.gender].to_numpy()
    age_values = ordered[columns.age].to_numpy()
    occupation_values = ordered[columns.occupation].to_numpy()
    region_values = ordered[columns.zip_region].to_numpy()
    if user_values.shape[0] == 1:
        bounds = np.asarray([0, 1])
    else:
        change = np.flatnonzero(user_values[1:] != user_values[:-1]) + 1
        bounds = np.concatenate((np.asarray([0]), change, np.asarray([user_values.shape[0]])))
    user_ids = []
    indptr = [0]
    indices = []
    values = []
    width = 0
    for left, right in zip(bounds[:-1], bounds[1:]):
        start = int(left)
        stop = int(right)
        movie_ids = [int(movie) for movie in movie_values[start:stop]]
        ratings = [float(rating) for rating in rating_values[start:stop]]
        size, row_indices, row_values = normalized_sparse_parts(
            movie_ids,
            ratings,
            str(gender_values[start]),
            int(age_values[start]),
            int(occupation_values[start]),
            str(region_values[start]),
            movie_index_size,
            demo.age_min,
            demo.age_max,
            demo.occupation_count,
            tuple(demo.zip_regions),
            demo.female_label,
            demo.male_label,
            demographic_weight,
            rating_max,
        )
        indices.extend(row_indices)
        values.extend(row_values)
        indptr.append(len(indices))
        width = size
        user_ids.append(int(user_values[start]))
    matrix = csr_matrix((values, indices, indptr), shape=(len(user_ids), width))
    return np.asarray(user_ids, dtype=np.int64), matrix, width


def neighbor_frame(user_ids: np.ndarray, neighbor_index: np.ndarray, distances: np.ndarray, user_column: str, neighbor_column: str, distance_column: str) -> pd.DataFrame:
    """Turn neighbor slots into a table of user, neighbor, and distance.

    Args:
        user_ids (np.ndarray): User id of each matrix row.
        neighbor_index (np.ndarray): Neighbor row numbers. Missing slots are -1.
        distances (np.ndarray): Euclidean distance for each slot.
        user_column (str): User id column name.
        neighbor_column (str): Neighbor id column name.
        distance_column (str): Distance column name.

    Returns:
        pd.DataFrame: One row per filled neighbor slot.
    """

    users = []
    neighbors = []
    neighbor_distances = []
    for row_number in range(int(user_ids.shape[0])):
        for slot in range(neighbor_index.shape[1]):
            neighbor_row = int(neighbor_index[row_number, slot])
            if neighbor_row < 0:
                continue
            users.append(int(user_ids[row_number]))
            neighbors.append(int(user_ids[neighbor_row]))
            neighbor_distances.append(float(distances[row_number, slot]))
    return pd.DataFrame(
        {
            user_column: users,
            neighbor_column: neighbors,
            distance_column: neighbor_distances,
        }
    )


class DemographicLshRecommender(BaseRecommender):
    """User-user collaborative filtering with bucketed random projection and demographics.

    Instance attributes:
        name (str): Model name, inherited from BaseRecommender.
    """

    def run(self, request: RecommendRequest) -> RecommendResult:
        """Find bucket neighbors and write rating predictions.

        Args:
            request (RecommendRequest): Train, test, candidates, and output paths.

        Returns:
            RecommendResult: Prediction table paths and neighbor timing.

        Raises:
            RuntimeError: When config is missing or an LSH setting is below 1.
        """

        started = time.perf_counter()
        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before LSH.")
        lsh = app_config.lsh
        if lsh.num_hash_tables < 1 or lsh.projections_per_table < 1 or lsh.neighbor_count < 1:
            raise RuntimeError("LSH hash tables, projections, and neighbor_count must be at least 1.")
        if lsh.target_bucket_size < 1:
            raise RuntimeError("LSH target_bucket_size must be at least 1.")
        columns = app_config.columns
        spark = open_spark()
        train = read_table(spark, request.train_path)
        test = read_table(spark, request.test_path).select(columns.user_id, columns.movie_id)
        candidates = read_table(spark, request.candidate_path).select(columns.user_id, columns.movie_id)
        profile_frame = train.select(
            columns.user_id,
            columns.movie_id,
            columns.rating,
            columns.gender,
            columns.age,
            columns.occupation,
            columns.zip_region,
        ).toPandas()
        user_ids, matrix, _width = user_matrix_from_profiles(
            profile_frame,
            int(request.movie_index_size),
            lsh.demographic_weight,
            app_config.evaluation.rating_max,
        )
        neighbor_started = time.perf_counter()
        found = search_buckets(
            matrix,
            lsh.num_hash_tables,
            lsh.projections_per_table,
            lsh.target_bucket_size,
            lsh.max_bucket_multiple,
            lsh.width_shrink_limit,
            lsh.neighbor_count,
            app_config.split.seed,
        )
        covered_users = int(np.sum(np.any(found.neighbor_index >= 0, axis=1)))
        neighbor_seconds = time.perf_counter() - neighbor_started
        print(
            "LSH neighbor edges",
            found.edge_count,
            "users with neighbors",
            covered_users,
            "bucket_width",
            round(found.bucket_width, 6),
            "neighbor_seconds",
            round(neighbor_seconds, 3),
            flush=True,
        )
        edges = neighbor_frame(
            user_ids,
            found.neighbor_index,
            found.distances,
            columns.user_id,
            columns.neighbor_id,
            columns.distance,
        )
        if edges.empty:
            edges = pd.DataFrame(
                {
                    columns.user_id: pd.Series(dtype="int64"),
                    columns.neighbor_id: pd.Series(dtype="int64"),
                    columns.distance: pd.Series(dtype="float64"),
                }
            )
        neighbors = spark.createDataFrame(edges)
        global_mean = float(train.agg(F.avg(F.col(columns.rating))).first()[0])
        user_means = train.groupBy(columns.user_id).agg(F.avg(F.col(columns.rating)).alias(columns.user_mean))
        test_predictions = predict_from_neighbors(
            test,
            neighbors,
            train,
            user_means,
            columns.user_id,
            columns.movie_id,
            columns.rating,
            columns.neighbor_id,
            columns.distance,
            columns.predicted_rating,
            columns.user_mean,
            global_mean,
            app_config.evaluation.rating_min,
            app_config.evaluation.rating_max,
        )
        candidate_predictions = predict_from_neighbors(
            candidates,
            neighbors,
            train,
            user_means,
            columns.user_id,
            columns.movie_id,
            columns.rating,
            columns.neighbor_id,
            columns.distance,
            columns.predicted_rating,
            columns.user_mean,
            global_mean,
            app_config.evaluation.rating_min,
            app_config.evaluation.rating_max,
        )
        write_table(test_predictions, request.test_output_path)
        write_table(candidate_predictions, request.candidate_output_path)
        return RecommendResult(
            model_name=self.name,
            test_predictions_path=request.test_output_path,
            candidate_predictions_path=request.candidate_output_path,
            neighbor_seconds=neighbor_seconds,
            model_seconds=time.perf_counter() - started,
        )
