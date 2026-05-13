import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import chi2
from distributions.base import BivariateDistribution
from config import SAMPLE_SIZES, OUTPUT_DIR


class ScatterEllipsePlotter:
    _SCALE = np.sqrt(chi2.ppf(0.9, df=2))

    def plot(self, distributions: list[BivariateDistribution]) -> None:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for dist in distributions:
            fig, axes = plt.subplots(1, len(SAMPLE_SIZES), figsize=(5 * len(SAMPLE_SIZES), 4))
            for col, n in enumerate(SAMPLE_SIZES):
                ax = axes[col]
                x, y = dist.sample(n)
                ax.scatter(x, y, s=15, alpha=0.6, label="Выборка")
                self._draw_ellipse(ax, x, y)
                ax.scatter(x.mean(), y.mean(), marker="x", s=100, color="orange", zorder=5, label="Центр")
                ax.set_title(self._make_title(dist, n), fontsize=9)
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.legend(fontsize=7)
                ax.grid(True)
                ax.set_aspect("equal", adjustable="datalim")
            fig.tight_layout()
            safe_name = dist.name.replace("(", "").replace(")", "").replace(",", "_")
            fig.savefig(os.path.join(OUTPUT_DIR, f"scatter_{safe_name}.jpeg"), dpi=150)
        plt.show(block=True)

    def _make_title(self, dist: BivariateDistribution, n: int) -> str:
        from distributions.mixture import BivariateNormalMixture
        from distributions.bivariate_normal import BivariateNormal
        if isinstance(dist, BivariateNormalMixture):
            return f"Двумерная смесь, n={n}"
        if isinstance(dist, BivariateNormal):
            return f"Двумерное нормальное, ρ={dist.rho}, n={n}"
        return f"{dist.name}, n={n}"

    def _draw_ellipse(self, ax: plt.Axes, x: np.ndarray, y: np.ndarray) -> None:
        cov = np.cov(x, y)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        order = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
        width = 2 * self._SCALE * np.sqrt(eigenvalues[0])
        height = 2 * self._SCALE * np.sqrt(eigenvalues[1])

        ellipse = mpatches.Ellipse(
            xy=(x.mean(), y.mean()),
            width=width,
            height=height,
            angle=angle,
            edgecolor="steelblue",
            facecolor="none",
            linewidth=2.0,
            label="Эллипс",
        )
        ax.add_patch(ellipse)
