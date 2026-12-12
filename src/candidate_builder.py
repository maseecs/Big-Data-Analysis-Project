"""Build the shared candidate lists used by every model.

This module is imported by the experiment. It is not run directly.
"""

import random

from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, IntegerType

import code.src.settings as settings
from code.src.contracts import BaseCandidateBuilder
from code.src.records import CandidateRequest, CandidateResult
from code.src.spark_runtime import open_spark, read_table, write_table


def sample_unseen_movies(
    user_id: int,
    seen_movies: list,
    catalog: tuple,
    sample_count: int,
    seed: int,
) -> list:
    """Draw movies a user did not rate in training.

    Args:
        user_id (int): User whose sample is being drawn.
        seen_movies (list): Movie ids present in that user's training rows.
        catalog (tuple): Movie ids that may be recommended.
        sample_count (int): How many unseen movies to draw.
        seed (int): Experiment seed. Combined with the user id so the draw is stable.

    Returns:
        list: Unique unseen movie ids. May be shorter than sample_count when the catalog is small.
    """

    generator = random.Random(int(seed) + int(user_id))
    seen = set(int(movie_id) for movie_id in list(seen_movies))
    picked = []
    picked_set = set()
    attempts = 0
    attempt_limit = max(sample_count * 50, sample_count + len(catalog))
    catalog_size = len(catalog)
    if catalog_size == 0:
        return picked
    while len(picked) < sample_count and attempts < attempt_limit:
        attempts += 1
        movie_id = int(catalog[generator.randrange(catalog_size)])
        if movie_id in seen or movie_id in picked_set:
            continue
        picked.append(movie_id)
        picked_set.add(movie_id)
    return picked


class SharedCandidateBuilder(BaseCandidateBuilder):
    """Adds relevant test movies and a fixed sample of unseen movies.

    Instance attributes:
        name (str): Name of this builder, inherited from BaseCandidateBuilder.
    """

    def run(self, request: CandidateRequest) -> CandidateResult:
        """Write one candidate row per user and movie.

        Relevant rows are held-out movies at or above the relevance threshold.
        Sampled rows are movies absent from that user's training ratings.
        A movie that is both sampled and relevant is stored once as relevant.

        Args:
            request (CandidateRequest): Train, test, catalog, and output path.

        Returns:
            CandidateResult: Path and row count.

        Raises:
            RuntimeError: When config is missing or no candidates are produced.
        """

        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before building candidates.")
        columns = app_config.columns
        spark = open_spark()
        train = read_table(spark, request.train_path)
        test = read_table(spark, request.test_path)
        movies = read_table(spark, request.movies_path)
        catalog = tuple(
            int(row[columns.movie_id])
            for row in movies.select(columns.movie_id).distinct().collect()
        )
        sample_count = app_config.evaluation.negative_sample_count
        seed = app_config.split.seed

        def draw(user_id: int, seen_movies: list) -> list:
            """Draw this user's unseen movies with the closed-over catalog.

            Args:
                user_id (int): User identifier.
                seen_movies (list): Training movie ids for that user.

            Returns:
                list: Sampled movie ids.
            """

            return sample_unseen_movies(user_id, seen_movies, catalog, sample_count, seed)

        draw_udf = F.udf(draw, ArrayType(IntegerType()))
        seen = train.groupBy(columns.user_id).agg(F.collect_set(columns.movie_id).alias("seen_movies"))
        sampled = seen.withColumn("sampled_movies", draw_udf(F.col(columns.user_id), F.col("seen_movies")))
        sampled_rows = sampled.select(
            columns.user_id,
            F.explode(F.col("sampled_movies")).alias(columns.movie_id),
        ).withColumn(columns.is_relevant, F.lit(False))
        relevant = (
            test.where(F.col(columns.rating) >= F.lit(app_config.evaluation.relevant_threshold))
            .select(columns.user_id, columns.movie_id)
            .withColumn(columns.is_relevant, F.lit(True))
        )
        combined = sampled_rows.unionByName(relevant)
        candidates = combined.groupBy(columns.user_id, columns.movie_id).agg(
            F.max(F.col(columns.is_relevant).cast("int")).cast("boolean").alias(columns.is_relevant)
        )
        candidates.cache()
        candidate_count = candidates.count()
        if candidate_count == 0:
            raise RuntimeError("Candidate lists are empty.")
        write_table(candidates, request.output_path)
        candidates.unpersist()
        return CandidateResult(candidate_path=request.output_path, candidate_count=int(candidate_count))
