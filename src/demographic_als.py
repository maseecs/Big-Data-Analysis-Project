"""Demographic-enhanced Spark ALS.

This module is imported by the experiment. It is not run directly.
ALS learns a rating from the training history. A correction, the average of
four training-residual means, is then added from the user's age group, gender,
occupation, and zip region.
"""

import time

from pyspark.ml.recommendation import ALS
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

import code.src.settings as settings
from code.src.contracts import BaseRecommender
from code.src.records import RecommendRequest, RecommendResult
from code.src.spark_runtime import open_spark, read_table, write_table


def apply_correction(
    frame: DataFrame,
    correction: DataFrame,
    user_column: str,
    movie_column: str,
    raw_column: str,
    correction_column: str,
    predicted_column: str,
    global_mean: float,
    rating_min: float,
    rating_max: float,
) -> DataFrame:
    """Add the demographic residual correction and clip the rating.

    Args:
        frame (DataFrame): ALS output with a raw prediction column.
        correction (DataFrame): One correction per user.
        user_column (str): User id column.
        movie_column (str): Movie id column.
        raw_column (str): ALS prediction column.
        correction_column (str): Correction column.
        predicted_column (str): Output prediction column.
        global_mean (float): Fill-in for an unseen movie.
        rating_min (float): Lowest allowed rating.
        rating_max (float): Highest allowed rating.

    Returns:
        DataFrame: User, movie, and clipped prediction.
    """

    joined = frame.join(F.broadcast(correction), user_column, "left")
    raw_value = F.col(raw_column)
    missing = raw_value.isNull() | F.isnan(raw_value)
    base = F.when(missing, F.lit(global_mean)).otherwise(raw_value)
    corrected = base + F.coalesce(F.col(correction_column), F.lit(0.0))
    clipped = F.least(F.lit(rating_max), F.greatest(F.lit(rating_min), corrected))
    return joined.select(F.col(user_column), F.col(movie_column), clipped.alias(predicted_column))


class DemographicAlsRecommender(BaseRecommender):
    """Spark ALS plus a demographic residual correction.

    Instance attributes:
        name (str): Model name, inherited from BaseRecommender.
    """

    def run(self, request: RecommendRequest) -> RecommendResult:
        """Train ALS, estimate the demographic correction, and write predictions.

        Args:
            request (RecommendRequest): Train, test, candidates, and output paths.

        Returns:
            RecommendResult: Prediction table paths.

        Raises:
            RuntimeError: When config is missing.
        """

        started = time.perf_counter()
        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before ALS.")
        columns = app_config.columns
        spark = open_spark()
        train = read_table(spark, request.train_path)
        test = read_table(spark, request.test_path).select(columns.user_id, columns.movie_id)
        candidates = read_table(spark, request.candidate_path).select(columns.user_id, columns.movie_id)
        raw_column = "prediction"
        correction_column = "demographic_correction"
        als = ALS(
            userCol=columns.user_id,
            itemCol=columns.movie_id,
            ratingCol=columns.rating,
            rank=app_config.als.rank,
            regParam=app_config.als.reg_param,
            maxIter=app_config.als.max_iter,
            coldStartStrategy="nan",
            seed=app_config.split.seed,
            nonnegative=False,
        )
        model = als.fit(train)
        global_mean = float(train.agg(F.avg(F.col(columns.rating))).first()[0])
        training_fit = model.transform(train).where(F.col(raw_column).isNotNull() & ~F.isnan(F.col(raw_column)))
        residuals = training_fit.withColumn("residual", F.col(columns.rating) - F.col(raw_column))
        age_bias = residuals.groupBy(columns.age).agg(F.avg("residual").alias("age_bias"))
        gender_bias = residuals.groupBy(columns.gender).agg(F.avg("residual").alias("gender_bias"))
        occupation_bias = residuals.groupBy(columns.occupation).agg(F.avg("residual").alias("occupation_bias"))
        zip_bias = residuals.groupBy(columns.zip_region).agg(F.avg("residual").alias("zip_bias"))
        users = train.select(
            columns.user_id, columns.age, columns.gender, columns.occupation, columns.zip_region
        ).dropDuplicates([columns.user_id])
        correction = (
            users.join(age_bias, columns.age, "left")
            .join(gender_bias, columns.gender, "left")
            .join(occupation_bias, columns.occupation, "left")
            .join(zip_bias, columns.zip_region, "left")
            .withColumn(
                correction_column,
                (
                    F.coalesce(F.col("age_bias"), F.lit(0.0))
                    + F.coalesce(F.col("gender_bias"), F.lit(0.0))
                    + F.coalesce(F.col("occupation_bias"), F.lit(0.0))
                    + F.coalesce(F.col("zip_bias"), F.lit(0.0))
                )
                / F.lit(4.0),
            )
            .select(columns.user_id, correction_column)
        )
        test_raw = model.transform(test)
        candidate_raw = model.transform(candidates)
        test_predictions = apply_correction(
            test_raw,
            correction,
            columns.user_id,
            columns.movie_id,
            raw_column,
            correction_column,
            columns.predicted_rating,
            global_mean,
            app_config.evaluation.rating_min,
            app_config.evaluation.rating_max,
        )
        candidate_predictions = apply_correction(
            candidate_raw,
            correction,
            columns.user_id,
            columns.movie_id,
            raw_column,
            correction_column,
            columns.predicted_rating,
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
            neighbor_seconds=0.0,
            model_seconds=time.perf_counter() - started,
        )
