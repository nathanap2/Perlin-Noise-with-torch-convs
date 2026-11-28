# Perlin noise as a transposed convolution

## Motivation

The first time I read the algorithm in its common description, it gave me the impression of a black magic recipe. I wanted a picture I could reason from. In signal-processing terms, imagine a regular grid of impulses and ask what shape a single impulse draws after filtering. For Perlin noise, each grid point carries two numbers: the components of its gradient. Each component scales a different motif.

![Four gradients build the outlined cell. The view widens to six by six cells, and neighboring gradients fill in the surrounding texture.](four_corners.gif)

Watch the upper-right corner of the outlined cell as the third arrow appears. Its blue lobe overlaps the red left by the first two gradients. The red fades, and part of the cell turns blue. Once the fourth corner is in place, follow the square as the view widens. The other gradients fill in the surrounding texture while every value inside the square stays fixed. Each motif reaches just one cell width from its node along either axis.

## From one gradient to two motifs

Measure the offset $(u,v)$ from a lattice point in cell widths. Inside its support, define $f(t)=3t^2-2t^3$ and $w=f(1-|u|)f(1-|v|)$. Set $w=0$ outside the square $[-1,1]^2$. A gradient $(a,b)$ then contributes

$$
(au+bv)w = a(uw) + b(vw).
$$

The two images $uw$ and $vw$ are the convolution weights. In array order the first points along rows and the second along columns. With a stride of one cell width in pixels, PyTorch places a copy at each lattice point and sums the overlaps. The notebook shows the window, displacement field and final kernel separately. [Original illustrated notebook](visualize_kernel.ipynb)

![Two gradient motifs and the resulting texture, first with cubic interpolation and then with a radial ripple](motifs.png)

Both rows use exactly the same gradient grid. In the second row each motif is multiplied by one radial cosine. Only the stored weights change. The plotting script renders both textures with the same Triton kernel and checks them against PyTorch. [Figure source](make_figure.py)

## Two ways to evaluate the same motifs

For cell size `s`, each motif has width `2s+1` and vanishes at its outer edge. At any given pixel, only the four corners of its cell can contribute. The pixel's position within that cell determines which two coefficients to read for each corner. We can slice those eight coefficients straight out of the convolution weights and reuse them at the same position in every cell. The resulting table has shape `(4, 2, s, s)`. This is a polyphase decomposition. [Related work on transposed and sub-pixel convolutions](https://arxiv.org/abs/1609.07009)

## GPU measurements

One 1024 × 1024 image, 16 × 16 pixels per cell. Median GPU time and middle 50% of 15 measurements, in microseconds per image.

| Method | Role | Median | Q1–Q3 |
|---|---|---:|---:|
| PyTorch transposed convolution, compiled | **This repo** (direct motif conv) | 3090.57 | 3072.41–3091.18 |
| **Triton, read motif coefficients from the table** | **This repo** (2D polyphase motif renderer) | **4.63** | **4.57–4.68** |
| Triton, evaluate cubic weights per pixel | Analytic control (same 2D kernel, no table) | 4.06 | 4.03–4.13 |
| Défossez, weighted corner sum, compiled | PyTorch baseline | 9.49 | 9.44–9.57 |
| Kantorov, repeated gradients and interpolation, compiled | PyTorch baseline | 12.07 | 11.49–12.37 |
| tasptz, unfolded cells and interpolation, compiled | PyTorch baseline | 4.85 | 4.81–4.88 |

With 2D cell-row tiling (loading each cell's four corner gradients once with `evict_last` and broadcasting across the cell's columns for `tile_pr` rows), the polyphase Triton table outperforms all compiled PyTorch baselines—including `tasptz`—across all six standard cubic configurations (by 4.5–20% in steady-state L2-hot timing, and tying or beating `tasptz` under `--flush-l2` DRAM timing at 1024 × 1024). The matched analytic Triton control remains slightly faster for simple cubic Perlin (`4.06` vs `4.63 µs` at 1024 × 1024, `s=16`), while the table keeps constant cost for arbitrary motifs. Maximum absolute error across all comparisons was below `1.5e-7`. [All six sizes, with quartiles and errors](benchmark_results.csv)

Measured on one RTX 4080 Laptop GPU with PyTorch 2.6.0+cu124, CUDA 12.4 and Triton 3.2.0. The experiment uses FP32 forward inference, one octave, one image, and fixed input shapes. All methods receive the same unit-norm gradients and cubic fade; sample positions start at the cell edge. Grid generation, table construction and compilation happen before timing. Each CUDA Graph replays 30 renders of the same input between CUDA events. Because a 1024 × 1024 FP32 image (4 MB) fits inside the GPU's 48 MB L2 cache, these medians measure steady-state L2-resident throughput with reused buffers; use `--flush-l2` or larger `--sides` to probe DRAM-bound throughput. Absolute timings on a laptop GPU can also shift between runs with boost-clock / power-state changes, and an interactive Python call includes additional launch overhead. [Benchmark source](benchmark.py)

The PyTorch comparisons adapt three earlier implementations to these shared conventions. Défossez sums the four corner contributions explicitly, Kantorov expands the gradient grid, and tasptz gathers corners with `unfold`. [Défossez notebook](https://gist.github.com/adefossez/0646dbe9ed4005480a2407c62aac8869) · [Kantorov gist](https://gist.github.com/vadimkantorov/ac1b097753f217c5c11bc2ff396e0a57) · [tasptz source](https://github.com/tasptz/pytorch-perlin-noise/blob/a2e9a09c25eae56e6a4c52db40ef66eb12aeb925/perlin_noise/perlin_noise.py)

## When does storing the motif pay off?

The second row of the figure uses a radial cosine. We compare the polyphase table against both a matched analytic Triton control and an unfolded compiled PyTorch adaptation (`radial_tasptz`) that evaluate the square root and cosine at each contributing corner. All renderers were checked against a convolution with the same ripple motif (maximum absolute error below `1.8e-7`). With 16-pixel cells, across three separate runs, the table was **2.26–2.41×** faster than analytic Triton and **3.19–3.38×** faster than compiled PyTorch at 512 × 512, and **2.88–3.05×** faster than analytic Triton and **3.96–4.17×** faster than compiled PyTorch at 1024 × 1024. Absolute times varied between runs with laptop GPU clock states; each ratio compares medians within one run. Table construction is outside the timing; these measurements apply when the motif is reused. [All radial measurements](radial_results.csv)

Reproduce each run with `python benchmark.py --radial --rounds 21 --launches 50`.

## Try it

Use a CUDA-enabled PyTorch environment with Triton and NumPy. Matplotlib regenerates the static figure. The CPU animation also uses Pillow (run `python make_animation.py`). Run from the repository root.

```python
import torch
from torch.nn.functional import normalize
from manage_kernel import build_perlin_transpose_conv
from phase_kernel import phase_table, render

with torch.inference_mode():
    gradients = normalize(torch.randn(1, 2, 33, 49, device="cuda"), dim=1)
    layer = build_perlin_transpose_conv(16).cuda()
    table = phase_table(layer.weight)
    image = render(gradients, table)  # 512 rows, 768 columns
    torch.testing.assert_close(image, layer(gradients)[0, 0, :-1, :-1],
                               rtol=0, atol=2e-6)
```

The Triton path takes one contiguous float32 grid. Its first gradient channel follows rows and its second follows columns. It returns the half-open image domain, dropping the convolution's final boundary row and column. For custom motifs, keep the outermost samples zero and rebuild the table when the weights change.

```sh
python benchmark.py
python make_figure.py
```

The benchmark prints CSV to standard output. Use `python benchmark.py --help` to change the sizes or number of repetitions.
