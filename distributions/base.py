from abc import ABC, abstractmethod
import numpy as np


class BivariateDistribution(ABC):
    @abstractmethod
    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def theoretical_correlation(self) -> float:
        ...
