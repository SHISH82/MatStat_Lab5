from abc import ABC, abstractmethod
import numpy as np


class CorrelationEstimator(ABC):
    @abstractmethod
    def estimate(self, x: np.ndarray, y: np.ndarray) -> float:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...
