from .base import BivariateDistribution
from .bivariate_normal import BivariateNormal
from .mixture import BivariateNormalMixture
from config import RHO_VALUES


def build_distributions() -> list[BivariateDistribution]:
    result: list[BivariateDistribution] = []
    for rho in RHO_VALUES:
        result.append(BivariateNormal(0.0, 0.0, 1.0, 1.0, rho))
    result.append(
        BivariateNormalMixture(
            components=[
                BivariateNormal(0.0, 0.0, 1.0, 1.0, 0.9),
                BivariateNormal(0.0, 0.0, 10.0, 10.0, -0.9),
            ],
            weights=[0.9, 0.1],
        )
    )
    return result
