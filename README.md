# Perlin noise as a transposed convolution

## Motivation

The first time I read the algorithm in its common description, it gave me the impression of a black magic recipe. I wanted a picture I could reason from. Coming from data science, I found one in a layer that every U-Net decoder uses: the up-convolution, also called transposed convolution. This page builds Perlin noise from it in three steps.

## Up-convolutions, one scalar at a time

A [U-Net](https://arxiv.org/abs/1505.04597) decoder or a GAN generator enlarges its feature maps with `ConvTranspose2d`. With a stride of `s` pixels, each input value stamps a copy of the kernel, scaled by that value, `s` pixels away from the copies of its neighbors. Where copies overlap, they add up.

![An up-convolution with stride 10: each input value scales the kernel, the scaled copy is stamped on the output, and overlapping stamps add up](upconv.gif)

Most animations of this layer draw it as an ordinary convolution sliding over an input with zeros inserted between the samples ([Dumoulin and Visin](https://arxiv.org/abs/1603.07285)). The stamping view computes the same thing and is easier to follow here.

The same operation happens with light. Put a slide carrying the kernel behind a sheet pierced at every node. Each hole acts as a pinhole camera and throws its own copy of the slide on the wall, and a half-closed hole throws a dimmer copy. The wall shows the sum of the copies: the up-convolution of the hole openings.

![A slide carrying the kernel shines through a sheet with one hole per node; each hole projects a copy of the slide onto the wall, where the copies add up](projector.png)

The kernel decides what the up-convolution draws. Measure the offset $(u,v)$ from a node in cell widths. With the tent kernel $(1-|u|)(1-|v|)$, the up-convolution performs bilinear upsampling, and [fully convolutional networks](https://arxiv.org/abs/1411.4038) initialize their up-convolutions this way. The animation uses the smoothstep window $w=f(1-|u|)f(1-|v|)$ instead, with $f(t)=3t^2-2t^3$ inside the square $[-1,1]^2$ and $w=0$ outside. Random input values then give value noise, the simpler cousin of Perlin noise. Because $f(t)+f(1-t)=1$, the four windows over any pixel sum to one, so a constant input gives a constant output. A learned up-convolution offers no such guarantee, and uneven overlaps are a known source of [checkerboard artifacts](https://distill.pub/2016/deconv-checkerboard/). [Figure source](make_upconv_figures.py)

## A gradient is two scalar up-convolutions

Perlin noise stores a gradient $(a,b)$ at each node instead of a value. Its contribution is the window times the dot product of the gradient with the offset:

$$
(au+bv)w = a(uw) + b(vw).
$$

The vector problem therefore splits into two scalar ones. The row components $a$ go through an up-convolution with the motif $uw$, the column components $b$ go through one with $vw$, and the two results add up. In PyTorch, this is a [single `ConvTranspose2d`](manage_kernel.py#L39-L52) with two input channels, one per component, whose weights are the two motifs.

![Row components up-convolved with the row motif, plus column components up-convolved with the column motif, equals Perlin noise](two_upconvs.png)

The animation below builds one cell with both components at once.

![Four gradients build the outlined cell. The view widens to six by six cells, and neighboring gradients fill in the surrounding texture.](four_corners.gif)

Watch the upper-right corner of the outlined cell as the third arrow appears. Its blue lobe overlaps the red left by the first two gradients. The red fades, and part of the cell turns blue. Once the fourth corner is in place, follow the square as the view widens. The other gradients fill in the surrounding texture while every value inside the square stays fixed. Each motif reaches just one cell width from its node along either axis. The notebook shows the window, displacement field and final kernel separately. [Original illustrated notebook](visualize_kernel.ipynb)

## Changing the motif

Seen this way, a single octave holds no mystery: it is one up-convolution of random gradients. The ingenuity of Perlin noise lies rather in choosing the simplest possible arrangement of impulses, a regular grid, and making up for that simplicity by summing octaves. The picture also suggests generalizations. Change the motif, or arrange the impulses differently, and other procedural noises appear. And because the motifs are ordinary weights, gradient descent can tune them so that the noise meets chosen criteria. Two sections below put this to work: a [radial motif rendered by the same code](#gpu-measurements), and [motifs learned to match a target spectrum](#learning-a-motif).

![Two gradient motifs and the resulting texture, first with cubic interpolation and then with a radial ripple](motifs.png)

Both rows use exactly the same gradient grid. In the second row each motif is multiplied by one radial cosine. Only the stored weights change. The plotting script renders both textures with the same Triton kernel and checks them against PyTorch. [Figure source](make_figure.py)

## Two ways to evaluate the same motifs

For cell size `s`, each motif has width `2s+1` and vanishes at its outer edge. At any given pixel, only the four corners of its cell can contribute. The pixel's position within that cell determines which two coefficients to read for each corner. We can slice those eight coefficients straight out of the convolution weights and reuse them at the same position in every cell. The resulting table has shape `(4, 2, s, s)`. This is a polyphase decomposition. [Related work on transposed and sub-pixel convolutions](https://arxiv.org/abs/1609.07009)

## GPU measurements

In short: for standard cubic Perlin, the polyphase table is not faster than existing code. For a motif that is costly to evaluate, it is the fastest method measured.

Besides the cubic motif, every method is timed with the ripple of the figure above, which multiplies both motifs by one radial cosine. The per-pixel Triton kernel and the PyTorch adaptation then compute a square root and a cosine for each of the four corners at every pixel. No existing implementation offers this motif, so its PyTorch version was written for this comparison.

**Time each method adds to the cost of writing one 1024 × 1024 image, in microseconds (lower is better).** Writing the image without computing anything takes 3.41 µs; each value is a method's time minus this floor, measured in the same run. The GPU overlaps computation with memory writes, so this is extra time rather than computation time, and its ratios exaggerate the differences in total time. Each value is the median of three runs of 15 measurements, with both motifs timed together; the runs differ by at most 0.07 µs (0.2 µs for the convolution). The best value in each column is in bold. PyTorch methods are compiled with `torch.compile`.

| Method | Cubic<br>4-px cells | Cubic<br>16-px cells | Ripple<br>4-px cells | Ripple<br>16-px cells |
|---|---:|---:|---:|---:|
| **[Polyphase table](phase_kernel.py#L7-L29) (this repo)**: a [Triton kernel](phase_kernel.py#L90-L115) reads each pixel's eight coefficients from the convolution weights, whatever the motif | 0.70 | 1.16 | **0.70** | **1.20** |
| **[Transposed convolution](manage_kernel.py#L39-L52) (this repo)**: the definition of the noise, as a PyTorch `ConvTranspose2d` | 312.3 | 3087 | 312.3 | 3087 |
| [Triton per pixel](phase_kernel.py#L116-L138) (control): the same kernel, computing the motif at each pixel | **0.45** | **0.58** | 3.55 | 9.66 |
| [Défossez](https://gist.github.com/adefossez/0646dbe9ed4005480a2407c62aac8869) ([adapted](benchmark.py#L63-L76)): weighted sum of the four corners | 1.07 | 0.96 | — | — |
| [Kantorov](https://gist.github.com/vadimkantorov/ac1b097753f217c5c11bc2ff396e0a57) ([adapted](benchmark.py#L78-L88)): gradients repeated over each cell, then interpolated | 0.96 | 0.78 | — | — |
| [tasptz](https://github.com/tasptz/pytorch-perlin-noise/blob/a2e9a09c25eae56e6a4c52db40ef66eb12aeb925/perlin_noise/perlin_noise.py) ([adapted](benchmark.py#L90-L106)): cell corners gathered with `unfold`, then interpolated | 0.86 | 0.79 | 4.26 | 4.39 |

The transposed convolution defines the noise but is not a practical renderer: cuDNN processes it as if zeros were inserted between the input samples, so almost all of its multiplications are by zero. With the cubic motif, no other method adds more than 1.2 µs. Comparing total times across the six configurations in the CSV (256, 512 and 1024 pixels per side, 4- and 16-pixel cells):

- **Cubic motif.** Triton per pixel is the fastest method in every run at 512 × 512 and 1024 × 1024. At 1024 × 1024 it leads the best compiled PyTorch baseline by 5% with 16-pixel cells and 10–11% with 4-pixel cells; at 512 × 512, by 2–4% and 4–7%. At 256 × 256, where every method is within 0.75 µs of the floor, compiled PyTorch is fastest. The polyphase table beats the best PyTorch baseline with 4-pixel cells at 512 × 512 (by 2%) and 1024 × 1024 (by 3–4%). It is slower in the other four configurations: by 2–3% and 9–10% with 16-pixel cells at those sizes, and by 11–20% at 256 × 256.
- **Ripple motif.** The polyphase table is the fastest method in every configuration and every run: 1.37–2.84× faster than Triton per pixel and 1.69–3.07× faster than compiled PyTorch. At 1024 × 1024, its time with the ripple is within 1% of its time with the cubic motif in the same runs. With 16-pixel cells at that size, the PyTorch adaptation itself beats Triton per pixel.
- **Flushed L2 cache** (`--flush-l2`, [measurements](benchmark_results_flush_l2.csv)). All methods move closer to the cost of writing the image to memory. With the cubic motif, the table is 6–17% slower than the fastest method with 16-pixel cells and within 3% of it with 4-pixel cells. With the ripple, it remains the fastest in 17 of the 18 runs, but the margins shrink: up to 1.42× over Triton per pixel, which was 5% faster in one run at 1024 × 1024 with 4-pixel cells, and 1.15–1.38× over compiled PyTorch.

Maximum absolute error against the convolution was below `1.8e-7` in every comparison. Table construction is outside the timing, so these measurements apply when the motif is reused. [All six sizes, three runs, with quartiles and errors](benchmark_results.csv)

Measured on one RTX 4080 Laptop GPU with PyTorch 2.6.0+cu124, CUDA 12.4 and Triton 3.2.0. The experiment uses FP32 forward inference, one octave, one image, and fixed input shapes. All methods receive the same unit-norm gradients and cubic fade; sample positions start at the cell edge. Grid generation, table construction and compilation happen before timing. Each CUDA Graph replays 30 renders of the same input between CUDA events, and the methods are timed in a shuffled order within each round. Without `--flush-l2`, a 1024 × 1024 FP32 image (4 MB) stays in the GPU's 48 MB L2 cache, so the measurements above reflect throughput with the image resident in L2. Absolute timings on a laptop GPU shift between runs with clock and power states, so only medians from the same run should be compared. An interactive Python call also adds launch overhead. [Benchmark source](benchmark.py)

The PyTorch comparisons keep the strategy of three earlier implementations: Défossez sums the four corner contributions explicitly, Kantorov expands the gradient grid, and tasptz gathers corners with `unfold`. Each is written for the compiler on equal terms: positions and fades are computed inside the compiled function, interpolation uses plain arithmetic, and the image is produced directly in row-major order. The Défossez and tasptz sources finish with a permute from cell-major to row-major order. In an earlier version of this benchmark that kept the permute, the table appeared faster than every baseline. That advantage came from the baselines' output layout, not from the table. Compiling the baselines with `--compile-mode max-autotune-no-cudagraphs` changed their 1024 × 1024 medians by at most 0.11 µs. [Défossez notebook](https://gist.github.com/adefossez/0646dbe9ed4005480a2407c62aac8869) · [Kantorov gist](https://gist.github.com/vadimkantorov/ac1b097753f217c5c11bc2ff396e0a57) · [tasptz source](https://github.com/tasptz/pytorch-perlin-noise/blob/a2e9a09c25eae56e6a4c52db40ef66eb12aeb925/perlin_noise/perlin_noise.py)

## Learning a motif

The motifs are ordinary convolution weights, so the same `ConvTranspose2d` can be trained. [learn_motif.py](learn_motif.py) asks for noise with an oriented band-pass spectrum: stripes at 30°, with a period of 12 pixels. Cubic Perlin has no oriented structure. Each of 600 Adam steps draws 16 fresh random gradient grids, renders them through the convolution, and compares their averaged, windowed periodogram with the target on a log scale. The motifs therefore learn a property of the noise, not of particular images. Only the outer edge is held at zero, so the result still fits the four-corner table.

![Target noise, cubic Perlin and two learned motifs, with the learned motifs and spectrum profiles](learned_motif.png)

Measured on 16 unseen gradient grids, 256 × 256 pixels with 16-pixel cells:

| Motif | Spectral loss | Out-of-band power | In-cell variance, min / max |
|---|---:|---:|---:|
| Cubic Perlin | 1.208 | 1.13% | 0.000 |
| Learned, spectrum only | 0.0044 | 0.09% | 0.015 |
| Learned, spectrum and flat variance | 0.0075 | 0.10% | 0.837 |
| Exemplars drawn from the target spectrum | 0.0038 | 0.09% | — |

Out-of-band power is the share of power where the target is below a thousandth of its peak. The exemplars are filtered white noise with exactly the target spectrum. Their row shows the best score this estimator reaches with 16 images.

Matching the averaged spectrum is not enough, because it ignores where a pixel sits inside its cell. At a lattice node, only the centre of one motif contributes; elsewhere, four motif samples do. With the spectrum alone, the in-cell variance spans a factor of 65. It is lowest near the nodes and along the cell edges, and the lattice shows as faint horizontal and vertical bands. For unit gradients with uniform directions, the variance at each position in a cell is exactly half the sum of its squared table coefficients. Adding the squared coefficient of variation of that variance to the loss removes the bands. The cost is a narrower spectral peak, so the stripes come out longer and more regular than in the target. With a shallow floor in the log-spectral loss, the optimizer flattened the variance with isolated spikes in the motif instead. The floor sits at 1e-4 of the target peak so that this leakage stays visible.

The learned motifs resemble Gabor wavelets in quadrature, which links this lattice noise to Gabor noise (Lagae et al., *Procedural noise using sparse Gabor convolution*, SIGGRAPH 2009). The figure renders them through `phase_table` and the Triton kernel, and checks the result against the convolution. The Triton renderer is forward-only, so training goes through the convolution.

## Try it

Use a CUDA-enabled PyTorch environment with Triton and NumPy. Matplotlib regenerates the static figures. The CPU animation also uses Pillow (run `python make_animation.py`). Run from the repository root.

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
python benchmark.py --runs 3              # benchmark_results.csv
python benchmark.py --runs 3 --flush-l2   # benchmark_results_flush_l2.csv
python make_figure.py
python learn_motif.py                     # learned_motif.png, about 10 s
```

The benchmark prints CSV to standard output. Use `python benchmark.py --help` to change the sizes or number of repetitions.
