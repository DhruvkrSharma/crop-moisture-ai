"""
Visualization utilities for crop classification and moisture analysis.
Generates overlay maps, heatmaps, charts, and dashboard components.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from io import BytesIO
from PIL import Image


def create_crop_overlay(image, crop_class, color_map, alpha=0.4):
    """
    Create a color overlay showing predicted crop type on the image.

    Args:
        image: RGB image array [H, W, 3] (0-255 or 0-1)
        crop_class: Predicted crop class ID
        color_map: Dict mapping class_id -> (R, G, B)
        alpha: Overlay transparency

    Returns:
        PIL Image with crop overlay
    """
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)

    h, w = image.shape[:2]
    overlay = np.zeros_like(image)
    color = color_map.get(crop_class, (128, 128, 128))
    overlay[:, :] = color

    blended = (image * (1 - alpha) + overlay * alpha).astype(np.uint8)
    return Image.fromarray(blended)


def create_moisture_heatmap(image, moisture_value, size=(224, 224)):
    """
    Generate a moisture heatmap overlay.

    Args:
        image: RGB image array [H, W, 3]
        moisture_value: Predicted moisture value [0, 1]
        size: Output image size

    Returns:
        PIL Image with moisture heatmap
    """
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)

    h, w = image.shape[:2]

    # Create gradient moisture map (simulate spatial variation)
    np.random.seed(int(moisture_value * 1000))
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    xx, yy = np.meshgrid(x, y)
    moisture_map = moisture_value + 0.15 * np.sin(3 * xx) * np.cos(2 * yy)
    moisture_map += np.random.normal(0, 0.05, (h, w))
    moisture_map = np.clip(moisture_map, 0, 1)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6), dpi=100)
    ax.imshow(image)
    im = ax.imshow(moisture_map, cmap="RdYlGn", alpha=0.5, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Moisture Index", shrink=0.8)
    ax.set_title(f"Moisture Heatmap (avg: {moisture_value:.2f})", fontsize=12)
    ax.axis("off")
    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def create_class_distribution_chart(class_probs, crop_names):
    """
    Create a bar chart of crop class probabilities.

    Args:
        class_probs: Array of class probabilities
        crop_names: Dict mapping class_id -> crop name

    Returns:
        PIL Image of the chart
    """
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

    colors = plt.cm.Set3(np.linspace(0, 1, len(class_probs)))
    names = [crop_names.get(i, f"Class {i}") for i in range(len(class_probs))]

    bars = ax.barh(names, class_probs, color=colors, edgecolor="white", linewidth=0.5)

    # Highlight top prediction
    top_idx = np.argmax(class_probs)
    bars[top_idx].set_edgecolor("#333")
    bars[top_idx].set_linewidth(2)

    ax.set_xlabel("Probability", fontsize=12)
    ax.set_title("Crop Type Classification Probabilities", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()

    for i, (bar, prob) in enumerate(zip(bars, class_probs)):
        if prob > 0.02:
            ax.text(prob + 0.01, i, f"{prob:.1%}", va="center", fontsize=9)

    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def create_area_pie_chart(crop_areas):
    """
    Create a pie chart showing area distribution by crop type.

    Args:
        crop_areas: Dict mapping crop_name -> area_percentage

    Returns:
        PIL Image of pie chart
    """
    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)

    labels = list(crop_areas.keys())
    sizes = list(crop_areas.values())
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct="%1.1f%%",
        startangle=140, pctdistance=0.85,
        wedgeprops=dict(width=0.5, edgecolor="white"),
    )

    for text in autotexts:
        text.set_fontsize(9)

    ax.set_title("Crop Area Distribution", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def create_moisture_histogram(moisture_values):
    """
    Create a histogram of moisture values.

    Args:
        moisture_values: List/array of moisture values

    Returns:
        PIL Image of histogram
    """
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)

    n, bins, patches = ax.hist(moisture_values, bins=20, edgecolor="white",
                                linewidth=0.5, alpha=0.8)

    # Color bars by moisture level
    cm = plt.cm.RdYlGn
    for i, (patch, b) in enumerate(zip(patches, bins)):
        patch.set_facecolor(cm(b))

    ax.axvline(np.mean(moisture_values), color="#333", linestyle="--",
               linewidth=2, label=f"Mean: {np.mean(moisture_values):.2f}")
    ax.set_xlabel("Moisture Index", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Moisture Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def create_training_curves(history):
    """
    Plot training history curves.

    Args:
        history: Dict with train_loss, val_loss, val_accuracy, val_f1, val_rmse

    Returns:
        PIL Image of training curves
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=100)

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0, 0].plot(epochs, history["train_loss"], "b-o", markersize=3, label="Train")
    axes[0, 0].plot(epochs, history["val_loss"], "r-o", markersize=3, label="Val")
    axes[0, 0].set_title("Loss Curves", fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy
    axes[0, 1].plot(epochs, history["val_accuracy"], "g-o", markersize=3)
    axes[0, 1].set_title("Validation Accuracy", fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].grid(True, alpha=0.3)

    # F1 Score
    axes[1, 0].plot(epochs, history["val_f1"], "m-o", markersize=3)
    axes[1, 0].set_title("Validation F1 Score", fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("F1 (Weighted)")
    axes[1, 0].grid(True, alpha=0.3)

    # RMSE
    axes[1, 1].plot(epochs, history["val_rmse"], "orange", marker="o", markersize=3)
    axes[1, 1].set_title("Moisture RMSE", fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("RMSE")
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Training History", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def create_ndvi_visualization(image, red_idx=0, nir_idx=3):
    """
    Create NDVI visualization from multi-band image.

    Args:
        image: Multi-band array [C, H, W]
        red_idx: Index of red band
        nir_idx: Index of NIR band

    Returns:
        PIL Image of NDVI map
    """
    from src.utils import compute_ndvi

    ndvi = compute_ndvi(image[nir_idx], image[red_idx])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=100)

    # RGB
    rgb = image[:3].transpose(1, 2, 0)
    if rgb.max() > 1:
        rgb = rgb / rgb.max()
    axes[0].imshow(rgb)
    axes[0].set_title("RGB Image", fontweight="bold")
    axes[0].axis("off")

    # NDVI
    im = axes[1].imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=1.0)
    axes[1].set_title("NDVI Map", fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], label="NDVI", shrink=0.8)

    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)
