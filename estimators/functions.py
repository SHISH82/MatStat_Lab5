import numpy as np
from scipy.stats import rankdata
from .base import CorrelationEstimator


class PearsonCorrelation(CorrelationEstimator):
    def estimate(self, x: np.ndarray, y: np.ndarray) -> float:
        n = len(x)
        mx, my = x.mean(), y.mean()
        k = ((x - mx) * (y - my)).mean()
        sx = np.sqrt(((x - mx) ** 2).mean())
        sy = np.sqrt(((y - my) ** 2).mean())
        return k / (sx * sy)

    @property
    def name(self) -> str:
        return "r"


class SpearmanCorrelation(CorrelationEstimator):
    def estimate(self, x: np.ndarray, y: np.ndarray) -> float:
        u = rankdata(x).astype(float)
        v = rankdata(y).astype(float)
        mu, mv = u.mean(), v.mean()
        k = ((u - mu) * (v - mv)).mean()
        su = np.sqrt(((u - mu) ** 2).mean())
        sv = np.sqrt(((v - mv) ** 2).mean())
        return k / (su * sv)

    @property
    def name(self) -> str:
        return "r_S"


class QuadrantCorrelation(CorrelationEstimator):
    def estimate(self, x: np.ndarray, y: np.ndarray) -> float:
        n = len(x)
        med_x = np.median(x)
        med_y = np.median(y)
        n1 = np.sum((x > med_x) & (y > med_y))
        n2 = np.sum((x < med_x) & (y > med_y))
        n3 = np.sum((x < med_x) & (y < med_y))
        n4 = np.sum((x > med_x) & (y < med_y))
        return ((n1 + n3) - (n2 + n4)) / n

    @property
    def name(self) -> str:
        return "r_Q"
