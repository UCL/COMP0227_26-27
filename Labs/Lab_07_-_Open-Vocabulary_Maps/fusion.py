"""Lab 07, Activity 4: fusing the labels of the views of each place in the room. Write the four functions below.

sim/semantic_map.py calls fuse(probs, cell, n_cells, rule). Each row of probs is one observation: CLIP's
probabilities of the L labels for one patch of one frame (each row sums to 1); cell[i] says which of the
n_cells cells of the room observation i fell in. Each function returns, for each cell, a score for each label
(an n_cells x L array); the map labels each cell with its highest-scoring label.

Useful: np.add.at(out, (rows, cols), values) and np.multiply.at(out, rows, values) accumulate into out, also
when the same row comes up many times (out[rows] += values would count it once).
"""
from __future__ import annotations

import numpy as np

RULES = ("majority", "product", "log-product", "dirichlet")
DIRICHLET_PRIOR = 1.0  # the pseudo-count of every label before any view (alpha_0)


def _not_written(name: str) -> None:
    print(f"\033[93mLab 07: {name}() in fusion.py is not written yet (Activity 4)\033[0m")
    return None


def majority(probs: np.ndarray, cell: np.ndarray, n_cells: int) -> np.ndarray | None:
    """Majority vote: each observation votes for its most probable label; a cell's score of a label is the
    number of votes it got."""
    return _not_written("majority")


def product(probs: np.ndarray, cell: np.ndarray, n_cells: int) -> np.ndarray | None:
    """Bayesian product: with the views independent given the label, and the same prior for every label, a
    cell's score of a label is the product of that label's probabilities over the cell's observations,
    normalised over the labels. Compute it as written: multiply, then normalise."""
    return _not_written("product")


def log_product(probs: np.ndarray, cell: np.ndarray, n_cells: int) -> np.ndarray | None:
    """The same product, in log space: the sum of the logarithms of the probabilities."""
    return _not_written("log_product")


def dirichlet(probs: np.ndarray, cell: np.ndarray, n_cells: int) -> np.ndarray | None:
    """Vote as a Dirichlet: the votes are the counts of a Dirichlet distribution over the cell's label
    probabilities, with the prior pseudo-count DIRICHLET_PRIOR for every label. A cell's score of a label is
    that label's posterior mean."""
    return _not_written("dirichlet")


def confidence(scores: np.ndarray, rule: str) -> np.ndarray | None:
    """dirichlet: how sure the map is of each cell's label (the posterior mean of the winning label).
    Other rules: None."""
    return scores.max(axis=1) if rule == "dirichlet" and scores is not None else None


def fuse(probs: np.ndarray, cell: np.ndarray, n_cells: int, rule: str) -> np.ndarray | None:
    if rule == "majority":
        return majority(probs, cell, n_cells)
    if rule == "product":
        return product(probs, cell, n_cells)
    if rule == "log-product":
        return log_product(probs, cell, n_cells)
    if rule == "dirichlet":
        return dirichlet(probs, cell, n_cells)
    raise ValueError(f"rule: one of {RULES}, not {rule!r}")
