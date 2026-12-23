"""Fields whose background is itself structured (confluent or badly defocused cells) must still be scored."""
import cv2
import numpy as np

from microqc.metrics import pixel_noise, segment_foreground, staining_metrics


def _scene(blur: float, texture: float, cells: bool = True, noise: float = 0.002, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((400, 400), 0.05, np.float32)
    dim = cv2.GaussianBlur(rng.normal(size=img.shape).astype(np.float32), (0, 0), 6)
    img += texture * np.abs(dim / dim.std())
    if cells:
        for y, x in rng.integers(20, 380, (40, 2)):
            cv2.circle(img, (int(x), int(y)), 9, 0.25, -1)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return np.clip(img + rng.normal(0, noise, img.shape).astype(np.float32), 0, 1)


def _valid(img: np.ndarray) -> bool:
    fg, frac = segment_foreground(img, "fluorescence")
    return bool(staining_metrics(img, img, "fluorescence", fg, frac)["fg_valid"])


def test_pixel_noise_ignores_structure():
    img = _scene(blur=2, texture=0.03, noise=0.004)
    assert abs(pixel_noise(img, np.ones(img.shape, bool)) / 0.004 - 1) < 0.1


def test_structured_background_is_not_an_empty_field():
    img = _scene(blur=12, texture=0.03)
    fg, _ = segment_foreground(img, "fluorescence")
    bg = img[~fg]
    spread = 1.4826 * np.median(np.abs(bg - np.median(bg)))
    assert img[fg].mean() - np.median(bg) < 5 * spread  # the case a background-spread gate calls empty
    assert _valid(img)


def test_blank_noise_field_is_still_empty():
    assert not any(_valid(_scene(blur=0, texture=0.0, cells=False, seed=s)) for s in range(5))
