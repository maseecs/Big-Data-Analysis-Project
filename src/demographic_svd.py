"""Paper baseline: demographic nearest neighbors blended with SVD.

This module is imported by the experiment. It is not run directly.
"""

import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import code.src.settings as settings
from code.src.contracts import BaseRecommender
from code.src.features import clip_rating, demographic_values
from code.src.records import RecommendRequest, RecommendResult
from code.src.spark_runtime import open_spark, write_table


def fit_surprise_model(train: pd.DataFrame, user_column: str, movie_column: str, rating_column: str, n_factors: int, n_epochs: int, learning_rate: float, regularization: float, seed: int, rating_min: float, rating_max: float):
    """Fit Surprise SVD on the training ratings.

    Args:
        train (pd.DataFrame): Training ratings.
        user_column (str): User id column.
        movie_column (str): Movie id column.
        rating_column (str): Rating column.
        n_factors (int): Latent factor count.
        n_epochs (int): Training passes.
        learning_rate (float): FunkSVD step size.
        regularization (float): FunkSVD penalty.
        seed (int): Surprise random seed.
        rating_min (float): Lowest rating Surprise should emit.
        rating_max (float): Highest rating Surprise should emit.

    Returns:
        SVD: Fitted Surprise model.
    """

    from surprise import SVD
    from surprise import Dataset
    from surprise import Reader

    rating_frame = train[[user_column, movie_column, rating_column]].copy()
    reader = Reader(rating_scale=(rating_min, rating_max))
    dataset = Dataset.load_from_df(rating_frame, reader)
    algorithm = SVD(
        n_factors=n_factors,
        n_epochs=n_epochs,
        lr_all=learning_rate,
        reg_all=regularization,
        random_state=seed,
        verbose=False,
    )
    algorithm.fit(dataset.build_full_trainset())
    return algorithm


def surprise_prediction(algorithm, user_id: int, movie_id: int) -> float:
    """Predict one rating with a fitted Surprise model.

    Args:
        algorithm (SVD): Fitted Surprise SVD.
        user_id (int): User identifier.
        movie_id (int): Movie identifier.

    Returns:
        float: Estimated rating.
    """

    return float(algorithm.predict(int(user_id), int(movie_id)).est)


class FunkSvdModel:
    """Small FunkSVD used when scikit-surprise is not installed.

    Instance attributes:
        name (str): Fixed label for this fallback fitter.
        global_mean (float): Mean training rating.
        user_bias (np.ndarray): Bias per user index.
        item_bias (np.ndarray): Bias per movie index.
        user_factors (np.ndarray): User factor matrix.
        item_factors (np.ndarray): Movie factor matrix.
        user_index (dict): Raw user id to row index. Built inside fit and kept for prediction.
        item_index (dict): Raw movie id to row index.
    """

    def __init__(self, name: str) -> None:
        """Store the fallback name.

        Args:
            name (str): Name of this fitter.
        """

        self.name = name
        self.global_mean = 0.0
        self.user_bias = np.zeros(0)
        self.item_bias = np.zeros(0)
        self.user_factors = np.zeros((0, 0))
        self.item_factors = np.zeros((0, 0))
        self.user_index = {}
        self.item_index = {}

    def run(self, train: pd.DataFrame, user_column: str, movie_column: str, rating_column: str, n_factors: int, n_epochs: int, learning_rate: float, regularization: float, seed: int) -> "FunkSvdModel":
        """Fit FunkSVD from a ratings table.

        Args:
            train (pd.DataFrame): Training ratings.
            user_column (str): User id column.
            movie_column (str): Movie id column.
            rating_column (str): Rating column.
            n_factors (int): Latent factor count.
            n_epochs (int): Training passes.
            learning_rate (float): Step size.
            regularization (float): Penalty on factors and biases.
            seed (int): NumPy seed.

        Returns:
            FunkSvdModel: This fitted instance.
        """

        users = [int(value) for value in train[user_column].tolist()]
        movies = [int(value) for value in train[movie_column].tolist()]
        ratings = [float(value) for value in train[rating_column].tolist()]
        unique_users = sorted(set(users))
        unique_movies = sorted(set(movies))
        self.user_index = {user_id: index for index, user_id in enumerate(unique_users)}
        self.item_index = {movie_id: index for index, movie_id in enumerate(unique_movies)}
        self.global_mean = float(sum(ratings) / float(len(ratings)))
        generator = np.random.default_rng(seed)
        self.user_bias = np.zeros(len(unique_users))
        self.item_bias = np.zeros(len(unique_movies))
        self.user_factors = generator.normal(0.0, 0.1, size=(len(unique_users), n_factors))
        self.item_factors = generator.normal(0.0, 0.1, size=(len(unique_movies), n_factors))
        user_rows = [self.user_index[user_id] for user_id in users]
        item_rows = [self.item_index[movie_id] for movie_id in movies]
        for _epoch in range(n_epochs):
            for row_index, rating in enumerate(ratings):
                user_row = user_rows[row_index]
                item_row = item_rows[row_index]
                estimate = self.global_mean + self.user_bias[user_row] + self.item_bias[item_row]
                estimate += float(self.user_factors[user_row].dot(self.item_factors[item_row]))
                error = rating - estimate
                self.user_bias[user_row] += learning_rate * (error - regularization * self.user_bias[user_row])
                self.item_bias[item_row] += learning_rate * (error - regularization * self.item_bias[item_row])
                previous_user = self.user_factors[user_row].copy()
                self.user_factors[user_row] += learning_rate * (
                    error * self.item_factors[item_row] - regularization * self.user_factors[user_row]
                )
                self.item_factors[item_row] += learning_rate * (error * previous_user - regularization * self.item_factors[item_row])
        return self

    def _predict(self, user_id: int, movie_id: int) -> float:
        """Predict one rating.

        Args:
            user_id (int): User identifier.
            movie_id (int): Movie identifier.

        Returns:
            float: Estimated rating, or the global mean when the id was absent from training.
        """

        user_row = self.user_index.get(int(user_id))
        item_row = self.item_index.get(int(movie_id))
        if user_row is None or item_row is None:
            return self.global_mean
        estimate = self.global_mean + float(self.user_bias[user_row]) + float(self.item_bias[item_row])
        estimate += float(self.user_factors[user_row].dot(self.item_factors[item_row]))
        return estimate


def neighbor_rating(user_id: int, movie_id: int, neighbor_ids: dict, ratings_by_movie: dict) -> float:
    """Mean training rating of demographic neighbors for one movie.

    Args:
        user_id (int): Target user.
        movie_id (int): Movie to score.
        neighbor_ids (dict): User id to neighbor ids. Local to the fitter.
        ratings_by_movie (dict): Movie id to a map of user id to rating.

    Returns:
        float: Neighbor mean, or NaN when no neighbor rated the movie.
    """

    movie_ratings = ratings_by_movie.get(movie_id)
    if movie_ratings is None:
        return float("nan")
    values = []
    for neighbor_id in neighbor_ids.get(user_id, ()):
        rating = movie_ratings.get(neighbor_id)
        if rating is not None:
            values.append(rating)
    if not values:
        return float("nan")
    return float(sum(values) / float(len(values)))


class DemographicSvdRecommender(BaseRecommender):
    """Blends SVD with the mean rating of demographically similar users.

    Instance attributes:
        name (str): Model name, inherited from BaseRecommender.
    """

    def run(self, request: RecommendRequest) -> RecommendResult:
        """Fit SVD and demographic KNN, then write both prediction tables.

        The mix is blend * svd + (1 - blend) * neighbor mean. When no neighbor
        rated the movie, the SVD rating is kept. scikit-surprise is used when
        it imports. Otherwise a small FunkSVD in this class is used.

        Args:
            request (RecommendRequest): Train, test, candidates, and output paths.

        Returns:
            RecommendResult: Prediction table paths.

        Raises:
            RuntimeError: When config is missing or training ratings are empty.
        """

        started = time.perf_counter()
        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before SVD.")
        columns = app_config.columns
        train = pd.read_parquet(request.train_path)
        test = pd.read_parquet(request.test_path)
        candidates = pd.read_parquet(request.candidate_path)
        if train.empty:
            raise RuntimeError("SVD received no training ratings.")
        for frame in (train, test, candidates):
            frame[columns.user_id] = frame[columns.user_id].astype(int)
            frame[columns.movie_id] = frame[columns.movie_id].astype(int)
        train[columns.rating] = train[columns.rating].astype(float)
        demo = app_config.demographics
        profiles = train[
            [columns.user_id, columns.gender, columns.age, columns.occupation, columns.zip_region]
        ].drop_duplicates([columns.user_id])
        profiles = profiles.sort_values(columns.user_id)
        user_ids = [int(value) for value in profiles[columns.user_id].tolist()]
        matrix_rows = []
        for record in profiles.itertuples(index=False):
            matrix_rows.append(
                demographic_values(
                    gender=str(getattr(record, columns.gender)),
                    age=int(getattr(record, columns.age)),
                    occupation=int(getattr(record, columns.occupation)),
                    zip_region=str(getattr(record, columns.zip_region)),
                    age_min=demo.age_min,
                    age_max=demo.age_max,
                    occupation_count=demo.occupation_count,
                    female_label=demo.female_label,
                    male_label=demo.male_label,
                    zip_regions=demo.zip_regions,
                )
            )
        matrix = np.vstack(matrix_rows)
        neighbor_started = time.perf_counter()
        neighbor_total = min(app_config.svd.neighbor_count + 1, len(user_ids))
        neighbors = NearestNeighbors(n_neighbors=neighbor_total, metric="euclidean")
        neighbors.fit(matrix)
        _distances, indices = neighbors.kneighbors(matrix)
        neighbor_ids = {}
        for row_index, user_id in enumerate(user_ids):
            picked = []
            for neighbor_index in indices[row_index]:
                neighbor_id = user_ids[int(neighbor_index)]
                if neighbor_id == user_id:
                    continue
                picked.append(neighbor_id)
                if len(picked) == app_config.svd.neighbor_count:
                    break
            neighbor_ids[user_id] = tuple(picked)
        neighbor_seconds = time.perf_counter() - neighbor_started
        ratings_by_movie = {}
        for record in train[[columns.user_id, columns.movie_id, columns.rating]].itertuples(index=False):
            movie_id = int(getattr(record, columns.movie_id))
            user_id = int(getattr(record, columns.user_id))
            movie_ratings = ratings_by_movie.get(movie_id)
            if movie_ratings is None:
                movie_ratings = {}
                ratings_by_movie[movie_id] = movie_ratings
            movie_ratings[user_id] = float(getattr(record, columns.rating))
        try:
            algorithm = fit_surprise_model(
                train,
                columns.user_id,
                columns.movie_id,
                columns.rating,
                app_config.svd.n_factors,
                app_config.svd.n_epochs,
                app_config.svd.learning_rate,
                app_config.svd.regularization,
                app_config.split.seed,
                app_config.evaluation.rating_min,
                app_config.evaluation.rating_max,
            )

            def svd_value(user_id: int, movie_id: int) -> float:
                """Predict with Surprise.

                Args:
                    user_id (int): User identifier.
                    movie_id (int): Movie identifier.

                Returns:
                    float: SVD rating.
                """

                return surprise_prediction(algorithm, user_id, movie_id)

        except ImportError:
            algorithm = FunkSvdModel(self.name).run(
                train,
                columns.user_id,
                columns.movie_id,
                columns.rating,
                app_config.svd.n_factors,
                app_config.svd.n_epochs,
                app_config.svd.learning_rate,
                app_config.svd.regularization,
                app_config.split.seed,
            )

            def svd_value(user_id: int, movie_id: int) -> float:
                """Predict with the fallback FunkSVD.

                Args:
                    user_id (int): User identifier.
                    movie_id (int): Movie identifier.

                Returns:
                    float: SVD rating.
                """

                return algorithm._predict(user_id, movie_id)

        blend = app_config.svd.blend
        rating_min = app_config.evaluation.rating_min
        rating_max = app_config.evaluation.rating_max

        def score_pairs(frame: pd.DataFrame) -> pd.DataFrame:
            """Score user-movie pairs with the blended model.

            Args:
                frame (pd.DataFrame): Rows with user and movie ids.

            Returns:
                pd.DataFrame: User, movie, and clipped prediction.
            """

            predicted_users = []
            predicted_movies = []
            predicted_values = []
            pair_count = 0
            for record in frame[[columns.user_id, columns.movie_id]].itertuples(index=False):
                pair_count += 1
                if pair_count % 100000 == 0:
                    print("SVD scored", pair_count, "pairs")
                user_id = int(getattr(record, columns.user_id))
                movie_id = int(getattr(record, columns.movie_id))
                svd_rating = svd_value(user_id, movie_id)
                neighbor_mean = neighbor_rating(user_id, movie_id, neighbor_ids, ratings_by_movie)
                if neighbor_mean != neighbor_mean:
                    blended = svd_rating
                else:
                    blended = blend * svd_rating + (1.0 - blend) * neighbor_mean
                predicted_users.append(user_id)
                predicted_movies.append(movie_id)
                predicted_values.append(clip_rating(blended, rating_min, rating_max))
            return pd.DataFrame(
                {
                    columns.user_id: predicted_users,
                    columns.movie_id: predicted_movies,
                    columns.predicted_rating: predicted_values,
                }
            )

        spark = open_spark()
        write_table(spark.createDataFrame(score_pairs(test)), request.test_output_path)
        write_table(spark.createDataFrame(score_pairs(candidates)), request.candidate_output_path)
        return RecommendResult(
            model_name=self.name,
            test_predictions_path=request.test_output_path,
            candidate_predictions_path=request.candidate_output_path,
            neighbor_seconds=neighbor_seconds,
            model_seconds=time.perf_counter() - started,
        )
