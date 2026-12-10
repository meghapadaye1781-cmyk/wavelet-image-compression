#!/usr/bin/env python3
"""Wavelet-based image compression using PyWavelets and sparse coefficient quantization."""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pywt


def load_image(path: str) -> tuple[np.ndarray, str]:
    """Load an image as uint8 grayscale or RGB."""
    img = Image.open(path)
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8), img.mode


def psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB."""
    a = original.astype(np.float64)
    b = reconstructed.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def pad_for_wavelet(image: np.ndarray, level: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad height and width to multiples of 2**level using symmetric extension."""
    h, w = image.shape[:2]
    multiple = 2 ** level
    pad_h = (-h) % multiple
    pad_w = (-w) % multiple
    if image.ndim == 2:
        padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode="symmetric")
    else:
        padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
    return padded.astype(np.float64), (h, w)


def decompose(image: np.ndarray, wavelet: str, level: int):
    """Apply a multilevel 2-D DWT independently to each color channel."""
    padded, original_shape = pad_for_wavelet(image, level)
    channels = [padded] if padded.ndim == 2 else [padded[..., c] for c in range(padded.shape[2])]
    coeffs = [
        pywt.wavedec2(channel, wavelet=wavelet, level=level, mode="periodization")
        for channel in channels
    ]
    return coeffs, original_shape, padded.shape


def flatten_coefficients(coeffs):
    """Flatten per-channel wavelet coefficients while retaining their layout metadata."""
    flat_channels = []
    layouts = []
    for channel_coeffs in coeffs:
        arrays = [channel_coeffs[0]]
        for detail in channel_coeffs[1:]:
            arrays.extend(detail)  # horizontal, vertical, diagonal
        shapes = [arr.shape for arr in arrays]
        flat_channels.append(np.concatenate([arr.ravel() for arr in arrays]))
        layouts.append(shapes)
    return flat_channels, layouts


def restore_coefficients(flat_channels, layouts):
    restored = []
    for flat, shapes in zip(flat_channels, layouts):
        arrays, offset = [], 0
        for shape in shapes:
            count = int(np.prod(shape))
            arrays.append(flat[offset:offset + count].reshape(shape))
            offset += count
        channel_coeffs = [arrays[0]]
        for i in range(1, len(arrays), 3):
            channel_coeffs.append(tuple(arrays[i:i + 3]))
        restored.append(channel_coeffs)
    return restored


def quantize(flat_channels, step: float, threshold: float):
    """Uniformly quantize coefficients and zero coefficients below threshold."""
    result = []
    for values in flat_channels:
        q = np.rint(values / step).astype(np.int32)
        q[np.abs(values) < threshold] = 0
        result.append(q)
    return result


def save_payload(path: Path, q_channels, layouts, original_shape, padded_shape,
                 mode, wavelet, level, step, threshold):
    metadata = {
        "layouts": layouts,
        "original_shape": list(original_shape),
        "padded_shape": list(padded_shape),
        "mode": mode,
        "wavelet": wavelet,
        "level": level,
        "step": step,
        "threshold": threshold,
    }
    arrays = {f"channel_{i}": q for i, q in enumerate(q_channels)}
    arrays["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **arrays)


def reconstruct_from_file(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        q_channels = [data[f"channel_{i}"].astype(np.float64)
                      for i in range(len(metadata["layouts"]))]
    coeffs = restore_coefficients(
        [q * metadata["step"] for q in q_channels], metadata["layouts"]
    )
    channels = [
        pywt.waverec2(c, wavelet=metadata["wavelet"], mode="periodization")
        for c in coeffs
    ]
    image = channels[0] if metadata["mode"] == "L" else np.stack(channels, axis=-1)
    h, w = metadata["original_shape"]
    image = np.clip(np.rint(image[:h, :w]), 0, 255).astype(np.uint8)
    return image


def compress(input_path: str, output_path: str, target_ratio: float,
             wavelet: str = "haar", level: int = 3):
    image, mode = load_image(input_path)
    coeffs, original_shape, padded_shape = decompose(image, wavelet, level)
    flat, layouts = flatten_coefficients(coeffs)

    # Search for a threshold that gives a file size near the requested ratio.
    # The saved NPZ includes metadata and uses ZIP/Deflate compression.
    original_bytes = Path(input_path).stat().st_size
    if original_bytes <= 0:
        raise ValueError("Input image is empty.")
    target_bytes = max(1, original_bytes / target_ratio)

    magnitudes = np.concatenate([np.abs(x) for x in flat])
    nonzero = magnitudes[magnitudes > 0]
    upper = float(np.max(nonzero)) if nonzero.size else 0.0
    low, high = 0.0, upper
    best = None
    best_diff = float("inf")
    temp_path = Path(output_path)

    # Binary search threshold. More thresholding generally yields a smaller payload.
    for _ in range(24):
        threshold = (low + high) / 2 if upper else 0.0
        q_channels = quantize(flat, step=max(1.0, threshold / 4.0), threshold=threshold)
        save_payload(temp_path, q_channels, layouts, original_shape, padded_shape,
                     mode, wavelet, level, max(1.0, threshold / 4.0), threshold)
        size = temp_path.stat().st_size
        diff = abs(size - target_bytes)
        if diff < best_diff:
            best_diff = diff
            best = (threshold, max(1.0, threshold / 4.0), size)
        if size > target_bytes:
            low = threshold
        else:
            high = threshold
    # Recreate the best candidate so the output exactly matches its reported metrics.
    threshold, step, _ = best
    q_channels = quantize(flat, step=step, threshold=threshold)
    save_payload(temp_path, q_channels, layouts, original_shape, padded_shape,
                 mode, wavelet, level, step, threshold)

    reconstructed = reconstruct_from_file(str(temp_path))
    compressed_bytes = temp_path.stat().st_size
    return {
        "input": input_path,
        "output": str(temp_path),
        "original_size_bytes": original_bytes,
        "compressed_size_bytes": compressed_bytes,
        "compression_ratio": original_bytes / compressed_bytes,
        "target_compression_ratio": target_ratio,
        "psnr_db": psnr(image, reconstructed),
        "wavelet": wavelet,
        "level": level,
        "threshold": threshold,
        "quantization_step": step,
        "reconstructed": reconstructed,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Wavelet image compression with quantization and PSNR evaluation."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compress", help="Compress an image and write a .npz payload.")
    c.add_argument("input", help="Input image path (PNG/JPEG/etc.)")
    c.add_argument("-o", "--output", default="compressed_image.npz")
    c.add_argument("-r", "--ratio", type=float, default=4.0,
                   help="Target ratio relative to the input file size (default: 4)")
    c.add_argument("-w", "--wavelet", default="haar", help="Wavelet name, e.g. haar, db2")
    c.add_argument("-l", "--level", type=int, default=3)

    d = sub.add_parser("decompress", help="Reconstruct an image from a .npz payload.")
    d.add_argument("input")
    d.add_argument("-o", "--output", default="reconstructed.png")

    e = sub.add_parser("evaluate", help="Compress each of three or more test images.")
    e.add_argument("images", nargs="+", help="Image paths (provide at least three)")
    e.add_argument("-r", "--ratio", type=float, default=4.0)
    e.add_argument("-w", "--wavelet", default="haar")
    e.add_argument("-l", "--level", type=int, default=3)
    e.add_argument("--out-dir", default="wavelet_results")

    args = parser.parse_args()
    if args.command == "compress":
        if args.ratio <= 1:
            parser.error("target ratio must be greater than 1")
        result = compress(args.input, args.output, args.ratio, args.wavelet, args.level)
        Image.fromarray(result.pop("reconstructed")).save("reconstructed_preview.png")
        print(json.dumps(result, indent=2))
    elif args.command == "decompress":
        image = reconstruct_from_file(args.input)
        Image.fromarray(image).save(args.output)
        print(f"Reconstructed image saved to: {args.output}")
    else:
        if len(args.images) < 3:
            parser.error("evaluate requires at least three test images")
        if args.ratio <= 1:
            parser.error("target ratio must be greater than 1")
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for image_path in args.images:
            output = out_dir / (Path(image_path).stem + ".npz")
            result = compress(image_path, str(output), args.ratio, args.wavelet, args.level)
            Image.fromarray(result.pop("reconstructed")).save(
                out_dir / (Path(image_path).stem + "_reconstructed.png")
            )
            rows.append(result)
        report = out_dir / "metrics.json"
        report.write_text(json.dumps(rows, indent=2))
        print(json.dumps(rows, indent=2))
        print(f"\nMetrics report: {report}")


if __name__ == "__main__":
    main()
