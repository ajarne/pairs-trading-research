"""Compare a genuinely related synthetic pair with two independent walks."""
import numpy as np
from hedgeresearch.cointegration import engle_granger_batch
from hedgeresearch.simulate import cointegrated_pair


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    y, x = cointegrated_pair(100, 252, rng, half_life=7)
    placebo = np.cumsum(rng.normal(0, .015, size=x.shape), axis=1)
    for label, other in [("Known relationship", y), ("Independent walks", placebo)]:
        p = engle_granger_batch(other, x)["pvalue"]
        print(f"{label}: {(p < .05).sum()}/{len(p)} pairs pass a 5% formation test.")
