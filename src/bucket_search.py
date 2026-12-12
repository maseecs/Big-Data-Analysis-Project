"""In-memory bucketed random-projection neighbor search.

This module is imported by the rating model and the speed benchmark. It is not run directly.
Each hash table projects the user vectors and keeps a bucket. Distance is computed
only for users who land in the same bucket.
"""

import numpy as np
from scipy.sparse import csr_matrix


class BucketNeighbors:
    """Neighbors found by bucketed random projection.

    Instance attributes:
        neighbor_index (np.ndarray): Row index of each neighbor, shape (users, neighbor slots). Missing slots are -1.
        distances (np.ndarray): Euclidean distance aligned with neighbor_index. Missing slots are infinite.
        bucket_width (float): Projection bucket width used for this search.
        edge_count (int): Filled neighbor slots.
    """

    def __init__(self, neighbor_index: np.ndarray, distances: np.ndarray, bucket_width: float, edge_count: int) -> None:
        """Store the neighbor lists.

        Args:
            neighbor_index (np.ndarray): Row index of each neighbor.
            distances (np.ndarray): Euclidean distance for each slot.
            bucket_width (float): Projection bucket width used for this search.
            edge_count (int): Filled neighbor slots.
        """

        self.neighbor_index = neighbor_index
        self.distances = distances
        self.bucket_width = bucket_width
        self.edge_count = edge_count


def bucket_width_for_target(projected: np.ndarray, user_count: int, projections_per_table: int, target_bucket_size: int) -> float:
    """Choose a bucket width whose average bucket is near the target size.

    The span is the central 98 percent of the projected values, so a few extreme
    dots do not make every user share one bucket.

    Args:
        projected (np.ndarray): Random projections, one column per projection.
        user_count (int): Number of user vectors.
        projections_per_table (int): Projections packed into one bucket key.
        target_bucket_size (int): Desired users per bucket.

    Returns:
        float: Positive bucket width.
    """

    flat = np.asarray(projected, dtype=np.float64).ravel()
    low = float(np.percentile(flat, 1))
    high = float(np.percentile(flat, 99))
    span = high - low
    if span <= 0.0:
        span = float(np.std(flat))
    if span <= 0.0:
        span = 1.0
    buckets_needed = max(1.0, float(max(user_count, 1)) / float(max(target_bucket_size, 1)))
    per_axis = buckets_needed ** (1.0 / float(max(projections_per_table, 1)))
    return span / per_axis


def pack_projection_codes(codes: np.ndarray) -> np.ndarray:
    """Pack the floor-codes of one hash table into one integer key.

    Args:
        codes (np.ndarray): Integer bucket coordinates, shape (users, projections).

    Returns:
        np.ndarray: One key per user.
    """

    if codes.shape[1] == 1:
        return codes[:, 0]
    keys = np.zeros(codes.shape[0], dtype=np.int64)
    for column in range(codes.shape[1]):
        keys = keys * np.int64(1000003) + codes[:, column]
    return keys


def largest_bucket_count(codes: np.ndarray, num_hash_tables: int, projections_per_table: int) -> int:
    """Return the most crowded bucket across the hash tables.

    Args:
        codes (np.ndarray): Floor of each projection divided by the bucket width.
        num_hash_tables (int): Number of independent hash tables.
        projections_per_table (int): Projections packed into one bucket key.

    Returns:
        int: Largest bucket occupancy. One when there are no users.
    """

    largest = 1
    for table in range(num_hash_tables):
        start = table * projections_per_table
        stop = start + projections_per_table
        keys = pack_projection_codes(codes[:, start:stop])
        _unique, counts = np.unique(keys, return_counts=True)
        if counts.size:
            largest = max(largest, int(counts.max()))
    return largest


def projection_codes(projected: np.ndarray, bucket_width: float, num_hash_tables: int, projections_per_table: int) -> np.ndarray:
    """Turn projections into integer bucket coordinates.

    Args:
        projected (np.ndarray): Random projections.
        bucket_width (float): Positive bucket width.
        num_hash_tables (int): Number of hash tables.
        projections_per_table (int): Projections in each table.

    Returns:
        np.ndarray: Integer codes, shape (users, tables times projections).
    """

    width = bucket_width
    if width <= 0.0:
        width = 1.0
    used = projected[:, : num_hash_tables * projections_per_table]
    return np.floor(used / width).astype(np.int64)


def choose_bucket_width(
    projected: np.ndarray,
    user_count: int,
    num_hash_tables: int,
    projections_per_table: int,
    target_bucket_size: int,
    max_bucket_multiple: int,
    width_shrink_limit: int,
) -> float:
    """Shrink the starting width until every bucket is within the size cap.

    A smaller width splits crowded buckets. The last attempted width is kept
    when the cap is still missed, and the caller can see the occupancy later.

    Args:
        projected (np.ndarray): Random projections.
        user_count (int): Number of user vectors.
        num_hash_tables (int): Number of hash tables.
        projections_per_table (int): Projections packed into one bucket key.
        target_bucket_size (int): Desired users per bucket.
        max_bucket_multiple (int): Largest allowed bucket, as a multiple of the target.
        width_shrink_limit (int): How many times the width may be halved.

    Returns:
        float: Bucket width used for the search.
    """

    width = bucket_width_for_target(projected, user_count, projections_per_table, target_bucket_size)
    cap = max(target_bucket_size, 1) * max(max_bucket_multiple, 1)
    attempts = max(width_shrink_limit, 0)
    for _attempt in range(attempts + 1):
        codes = projection_codes(projected, width, num_hash_tables, projections_per_table)
        if largest_bucket_count(codes, num_hash_tables, projections_per_table) <= cap:
            return width
        width = width / 2.0
    return width


def member_groups(keys: np.ndarray) -> list:
    """Group row numbers that share one bucket key.

    Args:
        keys (np.ndarray): One integer key per user.

    Returns:
        list: Arrays of row numbers. Groups of one user are omitted.
    """

    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    if sorted_keys.size == 0:
        return []
    change = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    bounds = np.concatenate((np.asarray([0]), change, np.asarray([sorted_keys.size])))
    groups = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        if int(right) - int(left) >= 2:
            groups.append(order[int(left) : int(right)])
    return groups


def merge_neighbor_slots(
    current_index: np.ndarray,
    current_distance: np.ndarray,
    extra_index: np.ndarray,
    extra_distance: np.ndarray,
    neighbor_count: int,
) -> tuple:
    """Keep the closest unique neighbors from two lists.

    Args:
        current_index (np.ndarray): Neighbor row numbers already kept. Missing slots are -1.
        current_distance (np.ndarray): Distances aligned with current_index.
        extra_index (np.ndarray): Newly found neighbor row numbers.
        extra_distance (np.ndarray): Distances aligned with extra_index.
        neighbor_count (int): Slots to keep.

    Returns:
        tuple: Updated index array and distance array, each of length neighbor_count.
    """

    joined_index = np.concatenate((current_index, extra_index)).astype(np.int32, copy=False)
    joined_distance = np.concatenate((current_distance, extra_distance)).astype(np.float64, copy=False)
    valid = joined_index >= 0
    joined_index = joined_index[valid]
    joined_distance = joined_distance[valid]
    kept_index = np.full(neighbor_count, -1, dtype=np.int32)
    kept_distance = np.full(neighbor_count, np.inf, dtype=np.float64)
    if joined_index.size == 0:
        return kept_index, kept_distance
    order = np.argsort(joined_distance, kind="mergesort")
    joined_index = joined_index[order]
    joined_distance = joined_distance[order]
    _unique, first = np.unique(joined_index, return_index=True)
    first = np.sort(first)
    joined_index = joined_index[first]
    joined_distance = joined_distance[first]
    order = np.argsort(joined_distance, kind="mergesort")
    chosen = order[:neighbor_count]
    count = int(chosen.size)
    kept_index[:count] = joined_index[chosen]
    kept_distance[:count] = joined_distance[chosen]
    return kept_index, kept_distance


def update_bucket(matrix: csr_matrix, members: np.ndarray, neighbor_index: np.ndarray, distances: np.ndarray, neighbor_count: int) -> None:
    """Add the closest users inside one bucket to the running neighbor lists.

    Args:
        matrix (csr_matrix): Normalized user vectors.
        members (np.ndarray): Row numbers that share this bucket.
        neighbor_index (np.ndarray): Neighbor slots updated in place.
        distances (np.ndarray): Distances updated in place.
        neighbor_count (int): Slots kept for each user.

    Returns:
        None: The neighbor arrays are updated in place.
    """

    local_count = min(neighbor_count, int(members.shape[0]) - 1)
    if local_count < 1:
        return
    block = matrix[members]
    dots = (block @ block.T).toarray()
    squared = np.asarray(block.multiply(block).sum(axis=1)).ravel()
    dist2 = squared[:, None] + squared[None, :] - 2.0 * dots
    np.maximum(dist2, 0.0, out=dist2)
    np.fill_diagonal(dist2, np.inf)
    picked = np.argpartition(dist2, local_count - 1, axis=1)[:, :local_count]
    for local_row in range(int(members.shape[0])):
        global_row = int(members[local_row])
        extra_index = members[picked[local_row]].astype(np.int32, copy=False)
        extra_distance = np.sqrt(dist2[local_row, picked[local_row]])
        updated_index, updated_distance = merge_neighbor_slots(
            neighbor_index[global_row],
            distances[global_row],
            extra_index,
            extra_distance,
            neighbor_count,
        )
        neighbor_index[global_row] = updated_index
        distances[global_row] = updated_distance


def project_matrix(matrix: csr_matrix, projection_count: int, seed: int) -> np.ndarray:
    """Project each row onto Gaussian vectors.

    Args:
        matrix (csr_matrix): One user vector per row.
        projection_count (int): Number of random vectors.
        seed (int): Seed for the Gaussian draws.

    Returns:
        np.ndarray: Projected values, shape (users, projection_count).

    Raises:
        ValueError: When there is nothing to project.
    """

    if matrix.shape[0] == 0 or projection_count < 1:
        raise ValueError("The bucket search needs at least one user and one projection.")
    generator = np.random.default_rng(seed)
    directions = generator.normal(size=(matrix.shape[1], projection_count))
    return matrix @ directions


def search_buckets(
    matrix: csr_matrix,
    num_hash_tables: int,
    projections_per_table: int,
    target_bucket_size: int,
    max_bucket_multiple: int,
    width_shrink_limit: int,
    neighbor_count: int,
    seed: int,
) -> BucketNeighbors:
    """Find nearest neighbors by comparing only co-bucket users.

    Args:
        matrix (csr_matrix): L2-normalized user vectors.
        num_hash_tables (int): Independent hash tables.
        projections_per_table (int): Projections packed into one bucket key.
        target_bucket_size (int): Desired users per bucket.
        max_bucket_multiple (int): Largest allowed bucket, as a multiple of the target.
        width_shrink_limit (int): How many times the width may be halved.
        neighbor_count (int): Neighbors kept for each user.
        seed (int): Seed for the random projections.

    Returns:
        BucketNeighbors: Neighbor row numbers, distances, the width used, and the edge count.

    Raises:
        ValueError: When a search setting is below 1 or the matrix is empty.
    """

    if num_hash_tables < 1 or projections_per_table < 1 or neighbor_count < 1:
        raise ValueError("Hash tables, projections, and neighbor_count must be at least 1.")
    if target_bucket_size < 1:
        raise ValueError("target_bucket_size must be at least 1.")
    user_count = int(matrix.shape[0])
    if user_count == 0:
        raise ValueError("The bucket search needs at least one user.")
    projected = project_matrix(matrix, num_hash_tables * projections_per_table, seed)
    width = choose_bucket_width(
        projected,
        user_count,
        num_hash_tables,
        projections_per_table,
        target_bucket_size,
        max_bucket_multiple,
        width_shrink_limit,
    )
    codes = projection_codes(projected, width, num_hash_tables, projections_per_table)
    neighbor_index = np.full((user_count, neighbor_count), -1, dtype=np.int32)
    distances = np.full((user_count, neighbor_count), np.inf, dtype=np.float64)
    kept = min(neighbor_count, max(user_count - 1, 0))
    if kept == 0:
        return BucketNeighbors(neighbor_index, distances, width, 0)
    for table in range(num_hash_tables):
        start = table * projections_per_table
        stop = start + projections_per_table
        keys = pack_projection_codes(codes[:, start:stop])
        for members in member_groups(keys):
            update_bucket(matrix, members, neighbor_index, distances, kept)
    edge_count = int(np.sum(neighbor_index >= 0))
    return BucketNeighbors(neighbor_index, distances, width, edge_count)


def shared_neighbor_fraction(exact_index: np.ndarray, found_index: np.ndarray) -> float:
    """Measure how many exact neighbors the bucket search also returned.

    Args:
        exact_index (np.ndarray): Exact neighbor row numbers, shape (users, slots). Missing slots are -1.
        found_index (np.ndarray): Bucket-search neighbor row numbers, same shape convention.

    Returns:
        float: Hits divided by the number of exact neighbor slots that were filled.
    """

    hits = 0
    total = 0
    user_count = int(exact_index.shape[0])
    for row_number in range(user_count):
        exact_neighbors = {int(value) for value in exact_index[row_number] if int(value) >= 0}
        if not exact_neighbors:
            continue
        found_neighbors = {int(value) for value in found_index[row_number] if int(value) >= 0}
        hits += len(exact_neighbors.intersection(found_neighbors))
        total += len(exact_neighbors)
    if total == 0:
        return 0.0
    return float(hits) / float(total)
