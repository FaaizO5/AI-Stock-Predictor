"""Statistical significance of directional accuracy (§7.7, §12.1).

A model can score 56% directional accuracy by luck on a short test set. A binomial
test against the null hypothesis p = 0.5 (a coin flip) tells us whether the skill
is real. We report the one-sided p-value (is accuracy significantly ABOVE 50%?).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from src.config import CONFIG


@dataclass
class SignificanceResult:
    n: int
    n_correct: int
    accuracy: float
    p_value: float
    significant: bool        # p < alpha AND accuracy > 0.5

    def as_dict(self) -> dict:
        return {"n": self.n, "n_correct": self.n_correct,
                "accuracy": self.accuracy, "p_value": self.p_value,
                "significant": self.significant}


def binomial_test(correct_mask: np.ndarray, alpha: float | None = None
                  ) -> SignificanceResult:
    """One-sided binomial test that directional accuracy exceeds 50%.

    ``correct_mask`` is a boolean array (True = direction predicted correctly).
    """
    alpha = CONFIG["evaluation"]["significance_alpha"] if alpha is None else alpha
    correct_mask = np.asarray(correct_mask).astype(bool)
    n = int(correct_mask.size)
    k = int(correct_mask.sum())
    accuracy = k / n if n else float("nan")

    if n == 0:
        return SignificanceResult(0, 0, float("nan"), float("nan"), False)

    # SciPy >=1.7 binomtest; one-sided 'greater'.
    p_value = stats.binomtest(k, n, 0.5, alternative="greater").pvalue
    significant = bool(p_value < alpha and accuracy > 0.5)
    return SignificanceResult(n, k, accuracy, float(p_value), significant)
