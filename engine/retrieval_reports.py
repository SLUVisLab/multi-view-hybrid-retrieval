"""Hotel-macro estimates and paired, hotel-cluster bootstrap intervals."""
import numpy as np


def hotel_bootstrap(per_query, repetitions=1000, seed=0):
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    labels = np.asarray(per_query["labels"])
    if not len(labels):
        raise ValueError("No queries available for bootstrap")
    hotels, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    names = sorted(per_query["hits"])
    values = []
    for name in names:
        rows = np.asarray(per_query["hits"][name], dtype=float)
        if rows.shape != labels.shape or not np.isfinite(rows).all():
            raise ValueError("Per-query metric rows must match finite query labels")
        values.append(np.bincount(inverse, weights=rows) / counts)
    matrix = np.stack(values, axis=1)
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, repetitions, 64):
        draws = rng.integers(len(hotels), size=(min(64, repetitions - start), len(hotels)))
        samples.append(matrix[draws].mean(axis=1))
    lower, upper = np.quantile(np.concatenate(samples), (0.025, 0.975), axis=0)
    estimates = matrix.mean(axis=0)
    return {"num_hotels": len(hotels), "repetitions": repetitions, "seed": seed,
            "confidence": 0.95, "unit": "hotel", "metrics": {
                name: {"estimate": float(estimates[i]), "lower": float(lower[i]), "upper": float(upper[i])}
                for i, name in enumerate(names)}}


def paired_bootstrap(reference, candidate, repetitions=1000, seed=0):
    if reference["labels"] != candidate["labels"]:
        raise ValueError("Paired comparisons require identical ordered query populations")
    names = reference["hits"].keys() & candidate["hits"].keys()
    if not names:
        raise ValueError("Paired comparisons have no shared metrics")
    difference = {"labels": reference["labels"], "hits": {
        name: (np.asarray(candidate["hits"][name]) - np.asarray(reference["hits"][name])).tolist()
        for name in names}}
    return hotel_bootstrap(difference, repetitions, seed)
