"""
Anti-Spoof Data Augmentation Pipeline
======================================
Albumentations-based augmentation strategies designed specifically for
**face liveness detection**.  Includes standard augmentations plus
domain-specific transforms that simulate spoofing artefacts:

Custom Anti-Spoof Transforms
-----------------------------
- **MoireEffect** — Overlays sinusoidal interference grids at random
  frequencies and orientations to simulate the moiré patterns produced
  when a screen is photographed / recorded (replay attacks).
- **RandomSunFlare** — Simulates specular glare and reflections
  typically visible on printed photos, poster attacks, or glossy screens.
- **GaussNoise** — Models the additional sensor noise & compression
  artefacts that appear in screen-recaptured images.

Usage
-----
    from src.augmentation import get_transforms_by_mode, get_val_transforms

    train_tfm = get_transforms_by_mode("combined", img_size=224)
    val_tfm   = get_val_transforms(img_size=224)

    # Available modes: "none", "basic", "advanced", "combined"
"""

from __future__ import annotations

import numpy as np
import cv2
import albumentations as A
from albumentations.core.transforms_interface import ImageOnlyTransform
from albumentations.pytorch import ToTensorV2

# ── ImageNet normalisation stats ─────────────────────────────────────
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


# =====================================================================
# Custom Transform  ·  Moiré Screen Artefacts
# =====================================================================
class MoireEffect(ImageOnlyTransform):
    """Simulate **moiré interference patterns** from replay attacks.

    Overlays multiple sinusoidal wave grids at random frequencies and
    rotation angles, mimicking the visible artefact when a camera
    captures an LCD / OLED screen.

    Parameters
    ----------
    freq_range : tuple[float, float]
        Min / max spatial frequency of the wave pattern (cycles per
        image dimension).  Higher → finer lines.
    alpha_range : tuple[float, float]
        Min / max blending opacity of the moiré overlay.
    num_waves : int
        Number of independent wave components to superpose.
    p : float
        Probability of applying this transform.
    """

    def __init__(
        self,
        freq_range:  tuple[float, float] = (30.0, 80.0),
        alpha_range: tuple[float, float] = (0.03, 0.12),
        num_waves:   int = 3,
        always_apply: bool = False,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.freq_range  = freq_range
        self.alpha_range = alpha_range
        self.num_waves   = num_waves

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        h, w = img.shape[:2]
        overlay = np.zeros((h, w), dtype=np.float32)

        for _ in range(self.num_waves):
            freq  = np.random.uniform(*self.freq_range)
            angle = np.random.uniform(0, np.pi)
            phase = np.random.uniform(0, 2 * np.pi)

            xs = np.arange(w, dtype=np.float32)
            ys = np.arange(h, dtype=np.float32)
            xx, yy = np.meshgrid(xs, ys)

            # Rotated sine-wave grid
            spatial = (xx * np.cos(angle) + yy * np.sin(angle)) / max(h, w)
            pattern = np.sin(2 * np.pi * freq * spatial + phase)
            overlay += pattern

        overlay /= self.num_waves                       # normalise to [-1, 1]
        alpha = np.random.uniform(*self.alpha_range)

        result = img.astype(np.float32) + alpha * 255.0 * overlay[..., np.newaxis]
        return np.clip(result, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("freq_range", "alpha_range", "num_waves")


# =====================================================================
# Custom Transform  ·  Screen Grid Lines
# =====================================================================
class ScreenGridLines(ImageOnlyTransform):
    """Overlay faint horizontal / vertical scan lines to mimic
    the sub-pixel grid visible on replayed screens.

    Parameters
    ----------
    line_spacing_range : tuple[int, int]
        Min / max pixel spacing between grid lines.
    intensity_range : tuple[float, float]
        Min / max darkening factor per line (0 = black, 1 = no change).
    p : float
        Probability of applying this transform.
    """

    def __init__(
        self,
        line_spacing_range: tuple[int, int] = (2, 6),
        intensity_range:    tuple[float, float] = (0.85, 0.95),
        always_apply: bool = False,
        p: float = 0.4,
    ):
        super().__init__(p=p)
        self.line_spacing_range = line_spacing_range
        self.intensity_range    = intensity_range

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        h, w = img.shape[:2]
        result = img.astype(np.float32)

        spacing   = np.random.randint(*self.line_spacing_range)
        intensity = np.random.uniform(*self.intensity_range)

        # Horizontal scan lines
        if np.random.random() > 0.5:
            result[::spacing, :, :] *= intensity
        # Vertical scan lines
        if np.random.random() > 0.5:
            result[:, ::spacing, :] *= intensity

        return np.clip(result, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("line_spacing_range", "intensity_range")


# =====================================================================
# Public API  ·  Transform Pipelines
# =====================================================================
def get_train_transforms(img_size: int = 224) -> A.Compose:
    """Return the **training** augmentation pipeline.

    Combines standard geometric / colour augmentations with
    domain-specific anti-spoof transforms.
    """
    return A.Compose([
        # ── Geometric ────────────────────────────────────────────
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.1, rotate_limit=15,
            border_mode=cv2.BORDER_REFLECT_101, p=0.5,
        ),
        A.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.85, 1.0),
            ratio=(0.9, 1.1),
            p=0.3,
        ),
        A.Resize(img_size, img_size),

        # ── Colour / brightness ──────────────────────────────────
        A.RandomBrightnessContrast(
            brightness_limit=0.15, contrast_limit=0.15, p=0.5,
        ),
        A.HueSaturationValue(
            hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15,
            p=0.4,
        ),
        A.ColorJitter(
            brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05,
            p=0.3,
        ),

        # ── Anti-Spoof  ·  specular glare (print / screen) ──────
        A.RandomSunFlare(
            flare_roi=(0.0, 0.0, 1.0, 0.5),
            src_radius=80,
            num_flare_circles_lower=1,
            num_flare_circles_upper=3,
            p=0.25,
        ),

        # ── Anti-Spoof  ·  sensor / compression noise ───────────
        A.GaussNoise(
            std_range=(0.03, 0.08),
            p=0.4,
        ),

        # ── Anti-Spoof  ·  moiré patterns (replay attack) ───────
        MoireEffect(
            freq_range=(30.0, 80.0),
            alpha_range=(0.03, 0.12),
            num_waves=3,
            p=0.35,
        ),

        # ── Anti-Spoof  ·  screen grid lines (replay attack) ────
        ScreenGridLines(
            line_spacing_range=(2, 6),
            intensity_range=(0.85, 0.95),
            p=0.3,
        ),

        # ── Blur (simulates out-of-focus recapture) ──────────────
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5)),
            A.MotionBlur(blur_limit=(3, 5)),
        ], p=0.25),

        # ── JPEG compression artefacts ───────────────────────────
        A.ImageCompression(quality_range=(60, 90), p=0.3),

        # ── Normalise & convert to tensor ────────────────────────
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 224) -> A.Compose:
    """Return the **validation / test** transform pipeline.

    Deterministic: resize + normalise only.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_basic_transforms(img_size: int = 224) -> A.Compose:
    """Return **basic** augmentations (geometric + colour only).

    No anti-spoof specific transforms.  Suitable as a baseline to
    measure the isolated effect of standard augmentation.
    """
    return A.Compose([
        # Geometric
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.1, rotate_limit=15,
            border_mode=cv2.BORDER_REFLECT_101, p=0.5,
        ),
        A.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.85, 1.0),
            ratio=(0.9, 1.1),
            p=0.3,
        ),
        A.Resize(img_size, img_size),

        # Colour / brightness
        A.RandomBrightnessContrast(
            brightness_limit=0.15, contrast_limit=0.15, p=0.5,
        ),
        A.HueSaturationValue(
            hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15,
            p=0.4,
        ),
        A.ColorJitter(
            brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05,
            p=0.3,
        ),

        # Blur & compression
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5)),
            A.MotionBlur(blur_limit=(3, 5)),
        ], p=0.25),
        A.ImageCompression(quality_range=(60, 90), p=0.3),

        # Normalise & tensor
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_advanced_transforms(img_size: int = 224) -> A.Compose:
    """Return **advanced anti-spoof** augmentations only.

    Simulates artefacts from print and replay attacks:
    specular glare, sensor noise, moire patterns, screen grid lines.
    """
    return A.Compose([
        A.Resize(img_size, img_size),

        # Specular glare (print / screen reflection)
        A.RandomSunFlare(
            flare_roi=(0.0, 0.0, 1.0, 0.5),
            src_radius=80,
            num_flare_circles_lower=1,
            num_flare_circles_upper=3,
            p=0.35,
        ),

        # Sensor / compression noise
        A.GaussNoise(
            std_range=(0.03, 0.08),
            p=0.5,
        ),

        # Moire interference (replay attack)
        MoireEffect(
            freq_range=(30.0, 80.0),
            alpha_range=(0.03, 0.12),
            num_waves=3,
            p=0.45,
        ),

        # Screen scan lines (replay attack)
        ScreenGridLines(
            line_spacing_range=(2, 6),
            intensity_range=(0.85, 0.95),
            p=0.4,
        ),

        # Normalise & tensor
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_transforms_by_mode(
    mode: str,
    img_size: int = 224,
) -> A.Compose:
    """Select augmentation pipeline by experiment mode.

    Parameters
    ----------
    mode : str
        One of ``"none"``, ``"basic"``, ``"advanced"``, ``"combined"``.
    img_size : int
        Target image size (default 224).

    Returns
    -------
    albumentations.Compose
    """
    dispatch = {
        "none":     get_val_transforms,
        "basic":    get_basic_transforms,
        "advanced": get_advanced_transforms,
        "combined": get_train_transforms,
    }
    if mode not in dispatch:
        raise ValueError(
            f"Unknown aug_mode '{mode}'. "
            f"Choose from: {list(dispatch.keys())}"
        )
    return dispatch[mode](img_size)
