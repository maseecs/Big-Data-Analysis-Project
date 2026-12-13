"""Score ranking lists and rating error.

This module is imported by the experiment. It is not run directly.
"""

import numpy as np
import pandas as pd

import recsys.settings as settings
from recsys.contracts import BaseEvaluator
from recsys.records import EvaluateRequest, MetricReport, RankingScore, RatingError


def rating_errors(test: pd.DataFrame, predictions: pd.DataFrame, user_column: str, movie_column: str, rating_column: str, predicted_column: str) -> RatingError:
    """Compute RMSE and MAE on held-out ratings.

    Args:
        test (pd.DataFrame): Observed held-out ratings.
        predictions (pd.DataFrame): Predicted ratings for those pairs.
        user_column (str): User id column.
        movie_column (str): Movie id column.
        rating_column (str): Observed rating column.
        predicted_column (str): Predicted rating column.

    Returns:
        RatingError: RMSE, MAE, and the number of scored ratings.

    Raises:
        RuntimeError: When any held-out pair has no prediction.
    """

    observed = test[[user_column, movie_column, rating_column]].copy()
    predicted = predictions[[user_column, movie_column, predicted_column]].drop_duplicates([user_column, movie_column])
    merged = observed.merge(predicted, on=[user_column, movie_column], how="left")
    if merged[predicted_column].isna().any():
        raise RuntimeError("Rating-error score is missing predictions for some held-out ratings.")
    error = merged[rating_column].astype(float) - merged[predicted_column].astype(float)
    rmse = float(np.sqrt(np.mean(np.square(error))))
    mae = float(np.mean(np.abs(error)))
    return RatingError(rmse=rmse, mae=mae, test_count=int(len(merged)))


def ranking_scores(candidates: pd.DataFrame, predictions: pd.DataFrame, user_column: str, movie_column: str, predicted_column: str, relevant_column: str, top_n: int) -> RankingScore:
    """Compute mean precision, recall, F1, and diversity.

    Precision, recall, and F1 are averaged over users who have at least one
    relevant movie. Diversity uses every user who received a list.

    Args:
        candidates (pd.DataFrame): Candidate movies and relevance flags.
        predictions (pd.DataFrame): Predicted ratings for those movies.
        user_column (str): User id column.
        movie_column (str): Movie id column.
        predicted_column (str): Predicted rating column.
        relevant_column (str): Relevance flag column.
        top_n (int): List length.

    Returns:
        RankingScore: Precision, recall, F1, diversity, ranked user count, and relevant user count.

    Raises:
        RuntimeError: When any candidate pair has no prediction.
    """

    keys = candidates[[user_column, movie_column, relevant_column]].copy()
    predicted = predictions[[user_column, movie_column, predicted_column]].drop_duplicates([user_column, movie_column])
    merged = keys.merge(predicted, on=[user_column, movie_column], how="left")
    if merged[predicted_column].isna().any():
        raise RuntimeError("Ranking score is missing predictions for some candidate movies.")
    merged[relevant_column] = merged[relevant_column].fillna(False).astype(bool)
    precision_values = []
    recall_values = []
    f1_values = []
    recommended = set()
    ranked_users = 0
    for _user_id, group in merged.groupby(user_column, sort=False):
        ordered = group.sort_values([predicted_column, movie_column], ascending=[False, True])
        top = ordered.head(top_n)
        ranked_users += 1
        for movie_id in top[movie_column].tolist():
            recommended.add(int(movie_id))
        relevant_ids = set(int(movie_id) for movie_id in ordered.loc[ordered[relevant_column], movie_column].tolist())
        if not relevant_ids:
            continue
        hits = 0
        for movie_id in top[movie_column].tolist():
            if int(movie_id) in relevant_ids:
                hits += 1
        if top_n <= 0:
            precision = 0.0
        else:
            precision = hits / float(top_n)
        recall = hits / float(len(relevant_ids))
        if precision + recall == 0.0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
    if precision_values:
        precision_mean = float(sum(precision_values) / float(len(precision_values)))
        recall_mean = float(sum(recall_values) / float(len(recall_values)))
        f1_mean = float(sum(f1_values) / float(len(f1_values)))
    else:
        precision_mean = 0.0
        recall_mean = 0.0
        f1_mean = 0.0
    if ranked_users > 0 and top_n > 0:
        diversity = float(len(recommended) / float(ranked_users * top_n))
    else:
        diversity = 0.0
    return RankingScore(
        precision=precision_mean,
        recall=recall_mean,
        f1=f1_mean,
        diversity=diversity,
        ranked_user_count=ranked_users,
        relevant_user_count=len(precision_values),
    )


class RankingEvaluator(BaseEvaluator):
    """Computes the paper metrics and the rating-error metrics.

    Instance attributes:
        name (str): Evaluator name, inherited from BaseEvaluator.
    """

    def run(self, request: EvaluateRequest) -> MetricReport:
        """Score one model's prediction tables.

        Args:
            request (EvaluateRequest): Observed ratings, candidates, and predictions.

        Returns:
            MetricReport: Precision, recall, F1, diversity, RMSE, and MAE.

        Raises:
            RuntimeError: When config is missing or predictions do not cover the pairs.
        """

        app_config = settings.config
        if app_config is None:
            raise RuntimeError("Config must be initialized before evaluation.")
        columns = app_config.columns
        test = pd.read_parquet(request.test_path)
        candidates = pd.read_parquet(request.candidate_path)
        test_predictions = pd.read_parquet(request.test_predictions_path)
        candidate_predictions = pd.read_parquet(request.candidate_predictions_path)
        for frame in (test, candidates, test_predictions, candidate_predictions):
            frame[columns.user_id] = frame[columns.user_id].astype(int)
            frame[columns.movie_id] = frame[columns.movie_id].astype(int)
        rating_error = rating_errors(
            test,
            test_predictions,
            columns.user_id,
            columns.movie_id,
            columns.rating,
            columns.predicted_rating,
        )
        ranking = ranking_scores(
            candidates,
            candidate_predictions,
            columns.user_id,
            columns.movie_id,
            columns.predicted_rating,
            columns.is_relevant,
            app_config.evaluation.top_n,
        )
        return MetricReport(
            model_name=request.model_name,
            precision=ranking.precision,
            recall=ranking.recall,
            f1=ranking.f1,
            diversity=ranking.diversity,
            rmse=rating_error.rmse,
            mae=rating_error.mae,
            ranked_user_count=ranking.ranked_user_count,
            relevant_user_count=ranking.relevant_user_count,
            test_count=rating_error.test_count,
        )
