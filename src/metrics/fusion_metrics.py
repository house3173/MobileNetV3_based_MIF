"""NumPy implementations of common image fusion metrics.

All metrics operate on float arrays in ``[0, 1]`` of shape ``(H, W)``. Where a
metric is defined for 8-bit images (e.g. EN, MI), inputs are quantised to
``uint8`` internally.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List

import numpy as np

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_uint8(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def _histogram(x: np.ndarray, bins: int = 256) -> np.ndarray:
    h, _ = np.histogram(x, bins=bins, range=(0, bins))
    h = h.astype(np.float64)
    s = h.sum()
    return h / s if s > 0 else h


def _joint_histogram(x: np.ndarray, y: np.ndarray, bins: int = 256) -> np.ndarray:
    h, _, _ = np.histogram2d(x.flatten(), y.flatten(), bins=bins, range=[[0, bins], [0, bins]])
    s = h.sum()
    return h / s if s > 0 else h


# ---------------------------------------------------------------------------
# Single-image metrics (fused only)
# ---------------------------------------------------------------------------
def entropy(fused: np.ndarray) -> float:
    """Shannon entropy of an 8-bit grayscale image."""
    p = _histogram(_to_uint8(fused))
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def standard_deviation(fused: np.ndarray) -> float:
    """Standard deviation of pixel intensities (image contrast)."""
    return float(np.std(_to_uint8(fused).astype(np.float64)))


def average_gradient(fused: np.ndarray) -> float:
    """Average gradient magnitude (image sharpness)."""
    f = _to_uint8(fused).astype(np.float64)
    gx = np.diff(f, axis=1)
    gy = np.diff(f, axis=0)
    gx = gx[: gy.shape[0], :]
    gy = gy[:, : gx.shape[1]]
    return float(np.mean(np.sqrt((gx ** 2 + gy ** 2) / 2.0)))


def mean_local_intensity(fused: np.ndarray, window: int = 3) -> float:
    """Average of local-window means -- a simple proxy for ``MLI``."""
    f = _to_uint8(fused).astype(np.float64)
    pad = window // 2
    fp = np.pad(f, pad, mode="reflect")
    H, W = f.shape
    acc = np.zeros_like(f)
    for i in range(window):
        for j in range(window):
            acc += fp[i : i + H, j : j + W]
    acc /= window * window
    return float(np.mean(acc))


# ---------------------------------------------------------------------------
# Pairwise / source-reference metrics
# ---------------------------------------------------------------------------
def mutual_information(fused: np.ndarray, mri: np.ndarray, pet: np.ndarray) -> float:
    """Sum of MI(F, MRI) and MI(F, PET) on 8-bit histograms."""
    return _mi(fused, mri) + _mi(fused, pet)


def _mi(a: np.ndarray, b: np.ndarray, bins: int = 256) -> float:
    a8 = _to_uint8(a)
    b8 = _to_uint8(b)
    pab = _joint_histogram(a8, b8, bins=bins)
    pa = pab.sum(axis=1)
    pb = pab.sum(axis=0)
    nz = pab > 0
    log_term = np.log2(pab[nz] / (pa[:, None] * pb[None, :])[nz] + 1e-12)
    return float(np.sum(pab[nz] * log_term))


def ssim_metric(fused: np.ndarray, mri: np.ndarray, pet: np.ndarray) -> float:
    """SSIM(F, MRI) + SSIM(F, PET) using ``skimage`` when available."""
    try:
        from skimage.metrics import structural_similarity as sk_ssim
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("scikit-image is required for SSIM metric") from e
    return float(sk_ssim(fused, mri, data_range=1.0) + sk_ssim(fused, pet, data_range=1.0))


def psnr_metric(fused: np.ndarray, mri: np.ndarray, pet: np.ndarray) -> float:
    """Mean PSNR between fused and each source."""
    eps = 1e-10
    mse_m = float(np.mean((fused - mri) ** 2)) + eps
    mse_p = float(np.mean((fused - pet) ** 2)) + eps
    return 0.5 * (10 * np.log10(1.0 / mse_m) + 10 * np.log10(1.0 / mse_p))


def scd_metric(fused: np.ndarray, mri: np.ndarray, pet: np.ndarray) -> float:
    """Sum of Correlations of Differences (Aslantas & Bendes, 2015)."""

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        a = a - a.mean()
        b = b - b.mean()
        denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b))) + 1e-10
        return float(np.sum(a * b) / denom)

    return corr(fused - pet, mri) + corr(fused - mri, pet)


def _sobel(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = kx.T
    from scipy.signal import convolve2d  # local import keeps base deps light

    gx = convolve2d(image, kx, mode="same", boundary="symm")
    gy = convolve2d(image, ky, mode="same", boundary="symm")
    return gx, gy


def qabf_metric(fused: np.ndarray, mri: np.ndarray, pet: np.ndarray) -> float:
    """Edge-based fusion quality Qabf (Xydeas & Petrovic, 2000)."""
    try:
        from scipy.signal import convolve2d  # noqa: F401  (used by _sobel)
    except ImportError:  # pragma: no cover
        # Fallback: use a NumPy-only Sobel via np.gradient (less accurate).
        def grad(img):
            gx = np.zeros_like(img)
            gy = np.zeros_like(img)
            gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) * 0.5
            gy[1:-1, :] = (img[2:, :] - img[:-2, :]) * 0.5
            return gx, gy
        gxa, gya = grad(mri)
        gxb, gyb = grad(pet)
        gxf, gyf = grad(fused)
    else:
        gxa, gya = _sobel(mri)
        gxb, gyb = _sobel(pet)
        gxf, gyf = _sobel(fused)

    def edge_strength_orientation(gx, gy):
        g = np.sqrt(gx ** 2 + gy ** 2)
        a = np.arctan2(gy, gx + 1e-10)
        return g, a

    ga, aa = edge_strength_orientation(gxa, gya)
    gb, ab = edge_strength_orientation(gxb, gyb)
    gf, af = edge_strength_orientation(gxf, gyf)

    def Q(gx_src, ax_src, gx_f, ax_f):
        Tg, kg, Dg = 0.9994, -15.0, 0.5
        Ta, ka, Da = 0.9879, -22.0, 0.8
        Gf = np.where(gx_src > gx_f, gx_f / (gx_src + 1e-10), gx_src / (gx_f + 1e-10))
        Af = 1 - np.abs(ax_src - ax_f) / (np.pi / 2)
        Qg = Tg / (1 + np.exp(kg * (Gf - Dg)))
        Qa = Ta / (1 + np.exp(ka * (Af - Da)))
        return Qg * Qa

    Qaf = Q(ga, aa, gf, af)
    Qbf = Q(gb, ab, gf, af)
    num = np.sum(Qaf * ga + Qbf * gb)
    den = np.sum(ga + gb) + 1e-10
    return float(num / den)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
MetricFn = Callable[..., float]

_METRIC_REGISTRY: Dict[str, MetricFn] = {
    "EN": lambda f, a, b: entropy(f),
    "SD": lambda f, a, b: standard_deviation(f),
    "AG": lambda f, a, b: average_gradient(f),
    "MLI": lambda f, a, b: mean_local_intensity(f),
    "MI": mutual_information,
    "Qabf": qabf_metric,
    "SSIM": ssim_metric,
    "SCD": scd_metric,
    "PSNR": psnr_metric,
}


def available_metrics() -> List[str]:
    """Return the names of all implemented metrics."""
    return list(_METRIC_REGISTRY.keys())


def compute_metrics(
    fused: np.ndarray,
    mri: np.ndarray,
    pet: np.ndarray,
    metric_names: Iterable[str],
) -> Dict[str, float]:
    """Compute the requested metrics for a fused/(MRI, PET) triple."""
    out: Dict[str, float] = {}
    for name in metric_names:
        if name not in _METRIC_REGISTRY:
            raise KeyError(f"Unknown metric: {name!r}")
        try:
            out[name] = float(_METRIC_REGISTRY[name](fused, mri, pet))
        except Exception:  # pragma: no cover - defensive
            out[name] = float("nan")
    return out
