from dataclasses import dataclass
import numpy as np
from distributions.base import BivariateDistribution
from estimators.base import CorrelationEstimator
from config import MONTE_CARLO_ITERATIONS


@dataclass
class MonteCarloResult:
    e_z: float
    d_z: float
    deviation: float


class MonteCarloCorrelationRunner:
    def run(
        self,
        dist: BivariateDistribution,
        estimator: CorrelationEstimator,
        n: int,
        iterations: int = MONTE_CARLO_ITERATIONS,
    ) -> MonteCarloResult:
        values = np.empty(iterations)
        for i in range(iterations):
            x, y = dist.sample(n)
            values[i] = estimator.estimate(x, y)
        e_z = values.mean()
        d_z = (values ** 2).mean() - e_z ** 2
        deviation = abs(e_z - dist.theoretical_correlation)
        return MonteCarloResult(e_z=e_z, d_z=d_z, deviation=deviation)
