"""Numeric encoding of MovieLens demographic fields.

This module is imported by the recommenders. It is not run directly.
"""

import math


def demographic_values(
    gender: str,
    age: int,
    occupation: int,
    zip_region: str,
    age_min: int,
    age_max: int,
    occupation_count: int,
    female_label: str,
    male_label: str,
    zip_regions: tuple,
) -> list:
    """Build one demographic feature row.

    Age is scaled between the configured age codes. Gender is 1 for the male
    label and 0 otherwise. Occupation and zip region are one-hot columns.
    An unknown zip region uses the last configured region.

    Args:
        gender (str): MovieLens gender code.
        age (int): MovieLens age-group code.
        occupation (int): MovieLens occupation code.
        zip_region (str): First-character zip region.
        age_min (int): Lowest age-group code.
        age_max (int): Highest age-group code.
        occupation_count (int): Number of occupation one-hot columns.
        female_label (str): Configured female code. Accepted so callers pass the config label through.
        male_label (str): Configured male code.
        zip_regions (tuple): Allowed zip regions, last entry used as the fallback.

    Returns:
        list: Age, gender, occupation one-hot, and zip-region one-hot values.
    """

    age_span = float(age_max - age_min)
    if age_span == 0.0:
        age_scaled = 0.0
    else:
        age_scaled = (float(age) - float(age_min)) / age_span
    if str(gender) == male_label:
        gender_value = 1.0
    elif str(gender) == female_label:
        gender_value = 0.0
    else:
        gender_value = 0.0
    values = [age_scaled, gender_value]
    occupation_index = int(occupation)
    if occupation_index < 0 or occupation_index >= occupation_count:
        occupation_index = 0
    for index in range(occupation_count):
        if index == occupation_index:
            values.append(1.0)
        else:
            values.append(0.0)
    region_tuple = tuple(str(region) for region in zip_regions)
    region_text = str(zip_region)
    if region_text not in region_tuple:
        region_text = region_tuple[-1]
    for candidate in region_tuple:
        if candidate == region_text:
            values.append(1.0)
        else:
            values.append(0.0)
    return values


def normalized_sparse_parts(
    movie_ids: list,
    ratings: list,
    gender: str,
    age: int,
    occupation: int,
    zip_region: str,
    movie_index_size: int,
    age_min: int,
    age_max: int,
    occupation_count: int,
    zip_regions: tuple,
    female_label: str,
    male_label: str,
    demographic_weight: float,
    rating_max: float,
) -> tuple:
    """Build a normalized sparse user vector as size, indices, and values.

    Movie positions hold rating divided by the rating maximum. Demographic
    positions follow them and are multiplied by demographic_weight. The whole
    vector is then divided by its Euclidean norm.

    Args:
        movie_ids (list): Movies this user rated in training.
        ratings (list): Ratings aligned with movie_ids.
        gender (str): MovieLens gender code.
        age (int): MovieLens age-group code.
        occupation (int): MovieLens occupation code.
        zip_region (str): First-character zip region.
        movie_index_size (int): Width reserved for movie ids.
        age_min (int): Lowest age-group code.
        age_max (int): Highest age-group code.
        occupation_count (int): Number of occupation one-hot columns.
        zip_regions (tuple): Allowed zip regions.
        female_label (str): Configured female code.
        male_label (str): Configured male code.
        demographic_weight (float): Scale applied before normalization.
        rating_max (float): Highest rating, used to scale movie entries.

    Returns:
        tuple: Vector size, sorted indices, and normalized values.
    """

    demo_values = demographic_values(
        gender=str(gender),
        age=int(age),
        occupation=int(occupation),
        zip_region=str(zip_region),
        age_min=age_min,
        age_max=age_max,
        occupation_count=occupation_count,
        female_label=female_label,
        male_label=male_label,
        zip_regions=zip_regions,
    )
    pairs = {}
    safe_max = float(rating_max)
    if safe_max == 0.0:
        safe_max = 1.0
    for movie_id, rating in zip(list(movie_ids), list(ratings)):
        pairs[int(movie_id)] = float(rating) / safe_max
    base = int(movie_index_size)
    for offset, value in enumerate(demo_values):
        weighted = float(value) * float(demographic_weight)
        if weighted != 0.0:
            pairs[base + offset] = weighted
    if not pairs:
        return (base + len(demo_values), [], [])
    norm = math.sqrt(sum(value * value for value in pairs.values()))
    if norm == 0.0:
        norm = 1.0
    indices = sorted(pairs)
    values = [pairs[index] / norm for index in indices]
    return (base + len(demo_values), indices, values)


def clip_rating(value: float, rating_min: float, rating_max: float) -> float:
    """Keep a predicted rating inside the MovieLens scale.

    Args:
        value (float): Unclipped prediction.
        rating_min (float): Lowest allowed rating.
        rating_max (float): Highest allowed rating.

    Returns:
        float: Prediction limited to the closed interval.
    """

    if value < rating_min:
        return float(rating_min)
    if value > rating_max:
        return float(rating_max)
    return float(value)
