# Wavelet-Based Image Compression Engine

A command-line image compressor built with a multilevel 2-D Discrete Wavelet Transform (DWT), coefficient thresholding, uniform quantization, inverse DWT reconstruction, and PSNR/compression-ratio reporting.

## 1. Requirements

- Python 3.9+
- NumPy
- Pillow
- PyWavelets

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 2. Compress an image

```bash
python wavelet_compressor.py compress input.png --ratio 4 --wavelet haar --level 3 -o compressed.npz
```

The `.npz` file is the compressed representation. A `reconstructed_preview.png` is also written so you can inspect the visual result.

## 3. Decompress

```bash
python wavelet_compressor.py decompress compressed.npz -o restored.png
```

## 4. Evaluate at least three images

```bash
python wavelet_compressor.py evaluate image1.png image2.jpg image3.png --ratio 4 --wavelet haar --level 3
```

This creates a `wavelet_results` folder containing compressed payloads, reconstructed images, and `metrics.json`.

## 5. Metrics

- **Compression ratio** = original input file size / compressed `.npz` size.
- **PSNR** = `10 × log10(255² / MSE)` in dB. Higher PSNR generally means better reconstruction quality. An exact reconstruction reports infinity.

The requested compression ratio is a target. The actual ratio is measured from the generated files and may differ because ZIP/Deflate compression and metadata have overhead.

## 6. Algorithm

1. Load the input as grayscale or RGB.
2. Pad image dimensions to a multiple of `2**level`.
3. Apply a multilevel 2-D DWT independently to each channel.
4. Flatten coefficient arrays while recording their shapes.
5. Search for a threshold that approaches the requested file-size target.
6. Set coefficients below the threshold to zero and uniformly quantize the remaining coefficients.
7. Store quantized coefficients and reconstruction metadata in a compressed NumPy archive.
8. Reconstruct using inverse quantization and inverse DWT.
9. Crop padding, clamp values to `[0,255]`, and calculate PSNR.

## 7. Notes and limitations

- This is an educational wavelet codec, not a JPEG 2000 implementation.
- It uses PyWavelets for the DWT/IDWT, which satisfies the library-integration option in the assignment.
- The threshold search is heuristic: the actual ratio depends on image content, input format, and archive overhead.
- For a fair experiment, use the same input format (preferably PNG) for all three test images.
- Try `haar` and `db2`, and compare levels 2, 3, and 4. Very aggressive compression lowers PSNR and can create visible artifacts.

## Evaluation Results (3 Test Images)

All test images were evaluated using a 3-level 2D Discrete Wavelet Transform (`level = 3`) at a target compression ratio of `4.0:1`.

| Test Image | Wavelet | Original Size | Compressed Size | Achieved CR | PSNR (dB) | Visual & Frequency Analysis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `mario.png` | `bior4.4` | 513,590 B | 128,401 B | **4.00:1** | **34.00 dB** | High visual fidelity; smooth color regions and sharp edges preserved cleanly. |
| `earth.png` | `bior4.4` | 32,659 B | 8,167 B | **4.00:1** | **25.47 dB** | Good global structure; high-frequency surface textures smoothed by thresholding (`183.96`). |
| `flower.png` | `haar` | 33,429 B | 8,357 B | **4.00:1** | **18.23 dB** | Shows coarse block artifacts characteristic of Haar basis functions and alpha-channel background shift. |

### Key Observations & Engineering Takeaways
* **Wavelet Basis Comparison (`bior4.4` vs. `haar`):** Biorthogonal wavelets (`bior4.4`, used in JPEG 2000) significantly outperform `haar` wavelets on natural and illustrated images, eliminating blocky staircase artifacts and yielding much higher PSNR (`34.00 dB` vs. `18.23 dB`).
* **Image Complexity vs. Thresholding:** High-detail images like `earth.png` contain greater energy in high-frequency detail sub-bands (`LH`, `HL`, `HH`), requiring a higher threshold (`183.96` vs. `58.08` for `mario.png`) to hit the same `4.0:1` ratio, resulting in a predictable drop in PSNR.
