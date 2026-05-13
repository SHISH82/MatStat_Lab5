import numpy as np
from .base import BivariateDistribution


class BivariateNormal(BivariateDistribution):
    def __init__(self, mu_x: float, mu_y: float, sigma_x: float, sigma_y: float, rho: float):
        self._mu_x = mu_x
        self._mu_y = mu_y
        self._sigma_x = sigma_x
        self._sigma_y = sigma_y
        self._rho = rho

    @property
    def mu_x(self) -> float:
        return self._mu_x

    @property
    def mu_y(self) -> float:
        return self._mu_y

    @property
    def sigma_x(self) -> float:
        return self._sigma_x

    @property
    def sigma_y(self) -> float:
        return self._sigma_y

    @property
    def rho(self) -> float:
        return self._rho

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        mean = [self._mu_x, self._mu_y]
        cov = [
            [self._sigma_x ** 2, self._rho * self._sigma_x * self._sigma_y],
            [self._rho * self._sigma_x * self._sigma_y, self._sigma_y ** 2],
        ]
        data = np.random.multivariate_normal(mean, cov, size=n)
        return data[:, 0], data[:, 1]

    @property
    def name(self) -> str:
        return f"N(0,0,1,1,{self._rho})"

    @property
    def theoretical_correlation(self) -> float:
        return self._rho
