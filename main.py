import numpy as np
from config import SAMPLE_SIZES
from distributions import build_distributions
from estimators import build_estimators
from runner import MonteCarloCorrelationRunner
from plotting import ScatterEllipsePlotter

np.random.seed(42)


def print_table(distributions, estimators, runner: MonteCarloCorrelationRunner) -> None:
    header = f"{'Distribution':<30} {'n':>6} {'Estimator':>10} {'E(z)':>8} {'D(z)':>8} {'|E-rho|':>8}"
    print(header)
    print("-" * len(header))
    for dist in distributions:
        for n in SAMPLE_SIZES:
            for est in estimators:
                result = runner.run(dist, est, n)
                print(
                    f"{dist.name:<30} {n:>6} {est.name:>10} "
                    f"{result.e_z:>8.4f} {result.d_z:>8.4f} {result.deviation:>8.4f}"
                )


def main() -> None:
    distributions = build_distributions()
    estimators = build_estimators()
    runner = MonteCarloCorrelationRunner()

    print_table(distributions, estimators, runner)

    plotter = ScatterEllipsePlotter()
    plotter.plot(distributions)


if __name__ == "__main__":
    main()
