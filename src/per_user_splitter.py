"""Hold out a stable fraction of each user's ratings.

This module is imported by the experiment. It is not run directly.
"""

from pyspark.sql import functions as F
from pyspark.sql.window import Window

import code.src.settings as settings
from code.src.contracts import BaseSplitter
from code.src.records import SplitRequest, SplitResult
from code.src.spark_runtime import open_spark, read_table, write_table


class PerUserSplitter(BaseSplitter):
    """Splits ratings inside each user with a hash order.

    Instance attributes:
        name (str): Name of this splitter, inherited from BaseSplitter.
    """

    def run(self, request: SplitRequest) -> SplitResult:
        """Write train and test tables with at least one rating in each.

        Args:
            request (SplitRequest): Joined ratings and output paths.

        Returns:
            SplitResult: Paths and row counts.

        Raises:
            RuntimeError: When config is missing or a user would have an empty side.
        """

        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before splitting.")
        user_column = app_config.columns.user_id
        movie_column = app_config.columns.movie_id
        spark = open_spark()
        ratings = read_table(spark, request.ratings_path)
        order_key = F.hash(F.col(user_column), F.col(movie_column), F.lit(app_config.split.seed))
        counted = ratings.withColumn("row_count", F.count(F.lit(1)).over(Window.partitionBy(user_column)))
        ordered = counted.withColumn(
            "row_number",
            F.row_number().over(Window.partitionBy(user_column).orderBy(order_key, F.col(movie_column))),
        )
        holdout_count = F.least(
            F.col("row_count") - F.lit(1),
            F.greatest(F.lit(1), F.floor((1.0 - app_config.split.train_ratio) * F.col("row_count"))),
        )
        labeled = ordered.withColumn("is_test", F.col("row_number") > (F.col("row_count") - holdout_count))
        data_columns = [column for column in ratings.columns]
        test = labeled.where(F.col("is_test")).select(*data_columns)
        train = labeled.where(~F.col("is_test")).select(*data_columns)
        train.cache()
        test.cache()
        train_count = train.count()
        test_count = test.count()
        train_users = train.select(user_column).distinct()
        test_users = test.select(user_column).distinct()
        missing_train = test_users.join(train_users, user_column, "left_anti").count()
        if missing_train != 0 or train_count == 0 or test_count == 0:
            raise RuntimeError("Per-user split left a side empty.")
        write_table(train, request.train_path)
        write_table(test, request.test_path)
        train.unpersist()
        test.unpersist()
        return SplitResult(
            train_path=request.train_path,
            test_path=request.test_path,
            train_count=int(train_count),
            test_count=int(test_count),
        )
