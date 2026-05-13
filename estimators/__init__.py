from .base import CorrelationEstimator
from .functions import PearsonCorrelation, SpearmanCorrelation, QuadrantCorrelation


def build_estimators() -> list[CorrelationEstimator]:
    return [PearsonCorrelation(), SpearmanCorrelation(), QuadrantCorrelation()]
