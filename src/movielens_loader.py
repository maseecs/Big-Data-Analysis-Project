"""Load MovieLens 1M text files and join user demographics.

This module is imported by the experiment. It is not run directly.
"""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

import code.src.settings as settings
from code.src.contracts import BaseLoader
from code.src.records import LoadRequest, LoadResult
from code.src.spark_runtime import open_spark, write_table


def read_separated_lines(spark: SparkSession, path: str, encoding: str, separator: str, field_count: int, value_column: str) -> DataFrame:
    """Read a MovieLens text file and split each line on the field separator.

    Args:
        spark (SparkSession): Active session.
        path (str): Text file path.
        encoding (str): File encoding.
        separator (str): Field separator. Spark treats this as a regular expression.
        field_count (int): Maximum number of fields to return.
        value_column (str): Name of the raw line column.

    Returns:
        DataFrame: One array column named parts.
    """

    lines = spark.read.option("encoding", encoding).text(path)
    kept = lines.where(F.length(F.trim(F.col(value_column))) > 0)
    return kept.select(F.split(F.col(value_column), separator, field_count).alias("parts"))


class MovieLensLoader(BaseLoader):
    """Joins ratings.dat to users.dat and writes the movie catalog.

    Instance attributes:
        name (str): Name of this loader, inherited from BaseLoader.
    """

    def run(self, request: LoadRequest) -> LoadResult:
        """Parse the three MovieLens files and write Parquet tables.

        Args:
            request (LoadRequest): Output locations for ratings and movies.

        Returns:
            LoadResult: Paths, vector width, and counts.

        Raises:
            RuntimeError: When config is missing or the ratings file joins to zero rows.
        """

        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before loading data.")
        columns = app_config.columns
        data = app_config.data
        spark = open_spark()
        rating_parts = read_separated_lines(
            spark,
            data.ratings_file,
            data.file_encoding,
            data.field_separator,
            data.ratings_field_count,
            columns.value,
        )
        ratings = rating_parts.select(
            F.col("parts").getItem(0).cast("int").alias(columns.user_id),
            F.col("parts").getItem(1).cast("int").alias(columns.movie_id),
            F.col("parts").getItem(2).cast("double").alias(columns.rating),
            F.col("parts").getItem(3).cast("long").alias(columns.timestamp),
        )
        user_parts = read_separated_lines(
            spark,
            data.users_file,
            data.file_encoding,
            data.field_separator,
            data.users_field_count,
            columns.value,
        )
        zip_text = F.col("parts").getItem(4)
        first_character = F.substring(zip_text, 1, 1)
        known_regions = [region for region in app_config.demographics.zip_regions if region != app_config.demographics.zip_regions[-1]]
        zip_region = F.when(first_character.isin(known_regions), first_character).otherwise(
            F.lit(app_config.demographics.zip_regions[-1])
        )
        users = user_parts.select(
            F.col("parts").getItem(0).cast("int").alias(columns.user_id),
            F.col("parts").getItem(1).alias(columns.gender),
            F.col("parts").getItem(2).cast("int").alias(columns.age),
            F.col("parts").getItem(3).cast("int").alias(columns.occupation),
            zip_text.alias(columns.zip_code),
            zip_region.alias(columns.zip_region),
        )
        movie_parts = read_separated_lines(
            spark,
            data.movies_file,
            data.file_encoding,
            data.field_separator,
            data.movies_field_count,
            columns.value,
        )
        movies = movie_parts.select(
            F.col("parts").getItem(0).cast("int").alias(columns.movie_id),
            F.col("parts").getItem(1).alias(columns.title),
            F.col("parts").getItem(2).alias(columns.genres),
        )
        joined = ratings.join(users, columns.user_id, "inner").where(
            F.col(columns.user_id).isNotNull()
            & F.col(columns.movie_id).isNotNull()
            & F.col(columns.rating).isNotNull()
        )
        joined.cache()
        rating_count = joined.count()
        if rating_count == 0:
            raise RuntimeError("Joined MovieLens ratings are empty.")
        user_count = joined.select(columns.user_id).distinct().count()
        movie_count = movies.select(columns.movie_id).distinct().count()
        rating_max = joined.agg(F.max(F.col(columns.movie_id))).first()[0]
        catalog_max = movies.agg(F.max(F.col(columns.movie_id))).first()[0]
        movie_index_size = int(max(rating_max, catalog_max)) + 1
        write_table(joined, request.output_path)
        write_table(movies.select(columns.movie_id), request.movies_output_path)
        joined.unpersist()
        return LoadResult(
            ratings_path=request.output_path,
            movies_path=request.movies_output_path,
            movie_index_size=movie_index_size,
            rating_count=int(rating_count),
            user_count=int(user_count),
            movie_count=int(movie_count),
        )
