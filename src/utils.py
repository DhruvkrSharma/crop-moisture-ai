"""
Utility functions for satellite image preprocessing.
Handles spectral index computation (NDVI, NDMI), normalization,
cloud masking, and band selection for Sentinel-2 data.
"""

import numpy as np
import yaml
import os
from pathlib import Path


def load_config(config_path: str = None) -> dict:
    """Load YAML configuration file."""
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs", "config.yaml"
        )
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def compute_ndvi(nir: np.ndarray, red: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Compute Normalized Difference Vegetation Index.
    NDVI = (NIR - Red) / (NIR + Red)

    Args:
        nir: Near-infrared band array (Band 8 in Sentinel-2)
        red: Red band array (Band 4 in Sentinel-2)
        eps: Small constant to avoid division by zero

    Returns:
        NDVI array in range [-1, 1]
    """
    nir = nir.astype(np.float32)
    red = red.astype(np.float32)
    ndvi = (nir - red) / (nir + red + eps)
    return np.clip(ndvi, -1.0, 1.0)


def compute_ndmi(nir: np.ndarray, swir: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Compute Normalized Difference Moisture Index.
    NDMI = (NIR - SWIR) / (NIR + SWIR)

    Args:
        nir: Near-infrared band array (Band 8 in Sentinel-2)
        swir: Short-wave infrared band array (Band 11 in Sentinel-2)
        eps: Small constant to avoid division by zero

    Returns:
        NDMI array in range [-1, 1]
    """
    nir = nir.astype(np.float32)
    swir = swir.astype(np.float32)
    ndmi = (nir - swir) / (nir + swir + eps)
    return np.clip(ndmi, -1.0, 1.0)


def compute_evi(nir: np.ndarray, red: np.ndarray, blue: np.ndarray,
                g: float = 2.5, c1: float = 6.0, c2: float = 7.5,
                l: float = 1.0, eps: float = 1e-8) -> np.ndarray:
    """
    Compute Enhanced Vegetation Index (EVI).
    EVI = G * (NIR - Red) / (NIR + C1*Red - C2*Blue + L)

    Args:
        nir: Near-infrared band array
        red: Red band array
        blue: Blue band array
        g, c1, c2, l: EVI coefficients

    Returns:
        EVI array
    """
    nir = nir.astype(np.float32)
    red = red.astype(np.float32)
    blue = blue.astype(np.float32)
    evi = g * (nir - red) / (nir + c1 * red - c2 * blue + l + eps)
    return np.clip(evi, -1.0, 1.0)


def apply_cloud_mask(image: np.ndarray, qa_band: np.ndarray) -> np.ndarray:
    """
    Apply cloud mask using Sentinel-2 QA60 band.
    Bits 10 and 11 indicate opaque and cirrus clouds respectively.

    Args:
        image: Multi-band image array [C, H, W]
        qa_band: QA60 quality assessment band [H, W]

    Returns:
        Cloud-masked image with cloud pixels set to 0
    """
    # Bit 10: opaque clouds, Bit 11: cirrus clouds
    cloud_mask = ((qa_band & (1 << 10)) != 0) | ((qa_band & (1 << 11)) != 0)
    masked = image.copy()
    masked[:, cloud_mask] = 0
    return masked


def normalize_bands(image: np.ndarray,
                    method: str = "minmax",
                    means: np.ndarray = None,
                    stds: np.ndarray = None) -> np.ndarray:
    """
    Normalize multi-band satellite image.

    Args:
        image: Image array [C, H, W]
        method: 'minmax' for [0,1] scaling, 'zscore' for standardization
        means: Per-channel means (for zscore)
        stds: Per-channel standard deviations (for zscore)

    Returns:
        Normalized image array
    """
    image = image.astype(np.float32)

    if method == "minmax":
        for c in range(image.shape[0]):
            band = image[c]
            bmin, bmax = band.min(), band.max()
            if bmax - bmin > 0:
                image[c] = (band - bmin) / (bmax - bmin)
            else:
                image[c] = 0.0

    elif method == "zscore":
        if means is not None and stds is not None:
            for c in range(image.shape[0]):
                image[c] = (image[c] - means[c]) / (stds[c] + 1e-8)
        else:
            for c in range(image.shape[0]):
                image[c] = (image[c] - image[c].mean()) / (image[c].std() + 1e-8)

    return image


def select_bands(image: np.ndarray,
                 band_indices: list = None) -> np.ndarray:
    """
    Select specific bands from a multi-band image.

    For Sentinel-2 (13 bands), typical selections:
      - RGB: Bands 4,3,2 (indices 3,2,1)
      - RGB+NIR: Bands 4,3,2,8 (indices 3,2,1,7)
      - With SWIR: Add Band 11 (index 10)

    Args:
        image: Multi-band image array [C, H, W]
        band_indices: List of band indices to select. If None, returns all.

    Returns:
        Selected bands array
    """
    if band_indices is None:
        return image
    return image[band_indices]


def resize_image(image: np.ndarray, target_size: int = 224) -> np.ndarray:
    """
    Resize multi-band image to target size using bilinear interpolation.

    Args:
        image: Image array [C, H, W]
        target_size: Target spatial dimension (square)

    Returns:
        Resized image [C, target_size, target_size]
    """
    from PIL import Image as PILImage

    c, h, w = image.shape
    resized = np.zeros((c, target_size, target_size), dtype=np.float32)

    for band in range(c):
        pil_img = PILImage.fromarray(image[band])
        pil_resized = pil_img.resize((target_size, target_size), PILImage.BILINEAR)
        resized[band] = np.array(pil_resized, dtype=np.float32)

    return resized


def stack_with_indices(image: np.ndarray,
                       red_idx: int = 0,
                       nir_idx: int = 3,
                       swir_idx: int = None) -> np.ndarray:
    """
    Stack original bands with computed vegetation indices.

    Args:
        image: Multi-band image [C, H, W] (already band-selected)
        red_idx: Index of red band in the selected image
        nir_idx: Index of NIR band in the selected image
        swir_idx: Index of SWIR band (None to skip NDMI)

    Returns:
        Image with appended NDVI (and NDMI) channels
    """
    bands = [image]

    # Compute and append NDVI
    ndvi = compute_ndvi(image[nir_idx], image[red_idx])
    bands.append(ndvi[np.newaxis, ...])

    # Compute and append NDMI if SWIR available
    if swir_idx is not None:
        ndmi = compute_ndmi(image[nir_idx], image[swir_idx])
        bands.append(ndmi[np.newaxis, ...])

    return np.concatenate(bands, axis=0)


def get_moisture_category(moisture_value: float) -> dict:
    """
    Categorize a moisture value into Low/Medium/High.

    Args:
        moisture_value: Moisture index value in [0, 1]

    Returns:
        Dictionary with label, color, and range information
    """
    config = load_config()
    categories = config.get("moisture_categories", {})

    for key, cat in categories.items():
        if cat["min"] <= moisture_value < cat["max"]:
            return {
                "category": key,
                "label": cat["label"],
                "color": cat["color"],
                "value": moisture_value
            }

    # Default fallback
    return {
        "category": "unknown",
        "label": "Unknown",
        "color": "#808080",
        "value": moisture_value
    }


def get_crop_name(class_id: int) -> str:
    """Get crop name from class ID using config."""
    config = load_config()
    crop_classes = config.get("crop_classes", {})
    return crop_classes.get(class_id, f"Unknown_{class_id}")


def create_color_map(num_classes: int = 13) -> dict:
    """
    Create a color map for crop classes visualization.

    Returns:
        Dictionary mapping class_id -> (R, G, B) tuples
    """
    # Curated colors for agricultural crop classes
    colors = {
        0: (255, 215, 0),     # Wheat - Gold
        1: (34, 139, 34),     # Rice - Forest Green
        2: (255, 165, 0),     # Maize - Orange
        3: (148, 103, 189),   # Sugarcane - Purple
        4: (255, 255, 255),   # Cotton - White
        5: (144, 238, 144),   # Soybean - Light Green
        6: (255, 255, 0),     # Mustard - Yellow
        7: (205, 133, 63),    # Potato - Brown
        8: (210, 180, 140),   # Groundnut - Tan
        9: (189, 183, 107),   # Barley - Dark Khaki
        10: (218, 165, 32),   # Millet - Goldenrod
        11: (107, 142, 35),   # Pulses - Olive
        12: (128, 128, 128),  # Other - Gray
    }
    return {k: v for k, v in colors.items() if k < num_classes}


def create_moisture_colormap():
    """Create a custom colormap for moisture visualization."""
    import matplotlib.colors as mcolors

    # Red (dry) -> Yellow (medium) -> Blue (wet)
    colors = ['#8B0000', '#FF4500', '#FFD700', '#32CD32', '#006400', '#00008B']
    return mcolors.LinearSegmentedColormap.from_list('moisture', colors, N=256)
