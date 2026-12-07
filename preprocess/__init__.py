"""Member D preprocessing. Public functions accept one uint8 RGB image."""
from io import BytesIO
import random

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import convolve


def _image(x):
    x = np.asarray(x)
    if x.dtype != np.uint8 or x.shape != (32, 32, 3):
        raise ValueError("Expected a 32x32 uint8 RGB image")
    return Image.fromarray(x)


_row, _col = np.indices((32, 32))
_radii = np.hypot(_row - 16, _col - 16).astype(int).ravel()
_ring_sizes = np.bincount(_radii)
_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)


def spectrum(x):
    rgb = np.asarray(_image(x))
    coeff = np.fft.fft2(rgb, axes=(0, 1))
    return np.log1p(np.abs(np.fft.fftshift(coeff, axes=(0, 1))))


def fft_image(x):
    return np.rint(spectrum(x) * (255 / np.log1p(32 * 32 * 255))).astype(np.uint8)


def fft_radial(x):
    magnitude = spectrum(x).mean(axis=2)
    return (np.bincount(_radii, weights=magnitude.ravel()) / _ring_sizes).astype(np.float32)


def noise_residual(x):
    rgb = np.asarray(_image(x), dtype=np.float32)
    return convolve(rgb, _kernel[:, :, None], mode="reflect")


def residual_image(x):
    return np.rint((noise_residual(x) + 1020) / 8).astype(np.uint8)


def residual_stats(x):
    residual = noise_residual(x)
    absolute = np.abs(residual)
    return np.stack([absolute.mean(axis=(0, 1)), residual.std(axis=(0, 1)),
                     np.percentile(absolute, 90, axis=(0, 1))], axis=1).ravel().astype(np.float32)


def jpeg(x, q=70):
    if not 1 <= q <= 100:
        raise ValueError("JPEG quality must be in 1..100")
    with BytesIO() as stream:
        _image(x).save(stream, format="JPEG", quality=q, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as decoded:
            return np.array(decoded.convert("RGB"))


def blur(x, sigma=1.0):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    return np.array(_image(x).filter(ImageFilter.GaussianBlur(radius=sigma)))


class RandomJpegBlur:
    """Train transform before resize/normalization. Preserves PIL or numpy input type."""

    def __call__(self, image):
        x = np.asarray(_image(image))
        if random.random() < 0.5:
            x = jpeg(x, random.randint(50, 95))
        if random.random() < 0.5:
            sigma = random.uniform(0.0, 1.5)
            if sigma > 0:
                x = blur(x, sigma)
        if isinstance(image, Image.Image):
            return Image.fromarray(x)
        return x.copy()
