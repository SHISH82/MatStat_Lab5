import numpy as np
from .base import BivariateDistribution
from .bivariate_normal import BivariateNormal


class BivariateNormalMixture(BivariateDistribution):
    def __init__(self, components: list[BivariateNormal], weights: list[float]):
        assert abs(sum(weights) - 1.0) < 1e-9
        self._components = components
        self._weights = weights

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        counts = np.random.multinomial(n, self._weights)
        xs, ys = [], []
        for comp, cnt in zip(self._components, counts):
            if cnt > 0:
                x, y = comp.sample(cnt)
                xs.append(x)
                ys.append(y)
        return np.concatenate(xs), np.concatenate(ys)

    @property
    def name(self) -> str:
        return "Mixture"

    @property
    def theoretical_correlation(self) -> float:
        cov_xy = 0.0
        for w, c in zip(self._weights, self._components):
            cov_xy += w * (c.rho * c.sigma_x * c.sigma_y + c.mu_x * c.mu_y)

        mean_x = sum(w * c.mu_x for w, c in zip(self._weights, self._components))
        mean_y = sum(w * c.mu_y for w, c in zip(self._weights, self._components))
        cov_xy -= mean_x * mean_y

        var_x = sum(w * (c.sigma_x ** 2 + c.mu_x ** 2) for w, c in zip(self._weights, self._components)) - mean_x ** 2
        var_y = sum(w * (c.sigma_y ** 2 + c.mu_y ** 2) for w, c in zip(self._weights, self._components)) - mean_y ** 2

        return cov_xy / (var_x ** 0.5 * var_y ** 0.5)
