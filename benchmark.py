"""Compare steady-state single-image synthesis with shared gradients and sample positions.

Every PyTorch baseline keeps the strategy of its source (explicit corner sum, expanded gradient
grid, unfolded cell corners) but is written for the compiler on equal terms: sample positions and
fades are computed inside the compiled function, interpolation is plain arithmetic, and the image
is produced directly in row-major order instead of being permuted afterwards.
`write_only` fills the output buffer without computing anything: it is the floor for any renderer.
The cubic motif and the ripple motif are timed in the same run, in a shuffled order, so their times compare.
"""
import argparse
import csv
import math
import random
import statistics
import sys

import torch
import torch.nn.functional as F
import triton

from manage_kernel import build_perlin_transpose_conv
from phase_kernel import phase_table, radial_weights, render


def fade(t):
    return t * t * (3 - 2 * t)


def lerp(a, b, w):
    return a + w * (b - a)


def methods(side, size, compile_mode):
    """Renderers for the cubic motif and for the ripple motif, keyed by (motif, method), with references."""
    cells = side // size
    grid = F.normalize(torch.randn(1, 2, cells + 1, cells + 1, device="cuda"), dim=1)
    layer = build_perlin_transpose_conv(size).cuda().eval()
    ripple = radial_weights(layer.weight)
    cubic_table, ripple_table = phase_table(layer.weight), phase_table(ripple)
    out = torch.empty(side, side, device="cuda")

    def compiled(fn):
        return torch.compile(fn, fullgraph=True, dynamic=False, mode=compile_mode)

    def cell_positions(g):
        # Offsets inside a cell, shaped to broadcast against (cell_row, pixel_row, cell_col, pixel_col).
        axis = torch.arange(size, device=g.device, dtype=g.dtype) / size
        return axis.view(1, size, 1, 1), axis.view(1, 1, 1, size)

    def unfolded_corners(g):
        # tasptz: gather the 4 corners of every cell with unfold; k = 2 * row_shift + col_shift.
        c = F.unfold(g, (2, 2)).view(2, 4, cells, 1, cells, 1)
        return [(c[0, k], c[1, k]) for k in range(4)]

    shifts = ((0, 0), (0, 1), (1, 0), (1, 1))

    def conv(g):
        return layer(g)[0, 0, :side, :side]

    def ripple_conv(g):
        return F.conv_transpose2d(g, ripple, stride=size, padding=size)[0, 0, :side, :side]

    def defossez(g):
        # Explicit weighted sum of the four corner contributions.
        row, col = cell_positions(g)
        gr, gc = g[0, 0], g[0, 1]
        def corner(i, j):
            return (gr[i:i + cells, j:j + cells].view(cells, 1, cells, 1),
                    gc[i:i + cells, j:j + cells].view(cells, 1, cells, 1))
        (r00, c00), (r01, c01), (r10, c10), (r11, c11) = corner(0, 0), corner(0, 1), corner(1, 0), corner(1, 1)
        wr, wc = 1 - fade(row), 1 - fade(col)
        total = wr * wc * (r00 * row + c00 * col)
        total = total + (1 - wr) * wc * (r10 * (row - 1) + c10 * col)
        total = total + wr * (1 - wc) * (r01 * row + c01 * (col - 1))
        total = total + (1 - wr) * (1 - wc) * (r11 * (row - 1) + c11 * (col - 1))
        return total.reshape(side, side)

    def kantorov(g):
        # Repeat each corner gradient over its cell at full resolution, then interpolate.
        frac = (torch.arange(side, device=g.device) % size).to(g.dtype) / size
        row, col = frac[:, None], frac[None, :]
        def dot(i, j):
            corner = g[0, :, i:i + cells, j:j + cells]
            repeated = corner.repeat_interleave(size, 1).repeat_interleave(size, 2)
            return repeated[0] * (row - i) + repeated[1] * (col - j)
        top = lerp(dot(0, 0), dot(1, 0), fade(row))
        bottom = lerp(dot(0, 1), dot(1, 1), fade(row))
        return lerp(top, bottom, fade(col))

    def tasptz(g):
        # Unfolded cell corners, four dot products, then interpolation along columns and rows.
        row, col = cell_positions(g)
        dots = [gr * (row - sr) + gc * (col - sc) for (gr, gc), (sr, sc) in zip(unfolded_corners(g), shifts)]
        values = lerp(lerp(dots[0], dots[1], fade(col)), lerp(dots[2], dots[3], fade(col)), fade(row))
        return values.reshape(side, side)

    def ripple_tasptz(g):
        # Same unfolded corners, with the ripple's square root and cosine evaluated at every corner.
        row, col = cell_positions(g)
        total = 0
        for (gr, gc), (sr, sc) in zip(unfolded_corners(g), shifts):
            dr, dc = row - sr, col - sc
            blend = (fade(row) if sr else 1 - fade(row)) * (fade(col) if sc else 1 - fade(col))
            blend = blend * torch.cos(2 * math.pi * torch.sqrt(dr * dr + dc * dc))
            total = total + blend * (gr * dr + gc * dc)
        return total.reshape(side, side)

    with torch.no_grad():
        cubic_reference = conv(grid)
        ripple_reference = ripple_conv(grid)
    functions = {("none", "write_only"): (lambda g: out.fill_(0.0), None)}
    for fn in (conv, defossez, kantorov, tasptz):
        functions[("cubic", fn.__name__)] = (compiled(fn), cubic_reference)
    functions[("cubic", "triton_analytic")] = (lambda g: render(g, cubic_table, tabulated=False), cubic_reference)
    functions[("cubic", "triton_table")] = (lambda g: render(g, cubic_table), cubic_reference)
    functions[("ripple", "conv")] = (compiled(ripple_conv), ripple_reference)
    functions[("ripple", "tasptz")] = (compiled(ripple_tasptz), ripple_reference)
    functions[("ripple", "triton_analytic")] = (
        lambda g: render(g, ripple_table, tabulated=False, direct_radial=True), ripple_reference)
    functions[("ripple", "triton_table")] = (lambda g: render(g, ripple_table), ripple_reference)
    return grid, functions


@torch.inference_mode()
def benchmark(run, side, size, rounds, launches, writer, flush_l2, compile_mode):
    grid, entries = methods(side, size, compile_mode)
    functions = {key: function for key, (function, _) in entries.items()}
    errors = {}
    for key, (function, reference) in entries.items():
        if reference is None:
            errors[key] = ""
            continue
        output = function(grid)
        torch.testing.assert_close(output, reference, rtol=0, atol=2e-6, msg=str(key))
        errors[key] = (output - reference).abs().max().item()
    flush_buf = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda") if flush_l2 else None
    graphs = {}
    for name, function in functions.items():
        for _ in range(3):
            function(grid)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(1 if flush_l2 else launches):
                function(grid)
        graphs[name] = graph
    torch.cuda.synchronize()
    times = {name: [] for name in functions}
    order = list(functions)
    rng = random.Random(23)
    for _ in range(rounds):
        rng.shuffle(order)
        for name in order:
            if flush_l2:
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(launches)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(launches)]
                for s, e in zip(starts, ends):
                    flush_buf.zero_()
                    s.record()
                    graphs[name].replay()
                    e.record()
                ends[-1].synchronize()
                elapsed_ms = sum(s.elapsed_time(e) for s, e in zip(starts, ends))
            else:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graphs[name].replay()
                end.record()
                end.synchronize()
                elapsed_ms = start.elapsed_time(end)
            times[name].append(1000 * elapsed_ms / launches)
    for (motif, name), samples in times.items():
        q1, _, q3 = statistics.quantiles(samples, method="inclusive")
        writer.writerow([run, side, size, motif, name, round(statistics.median(samples), 2),
                         round(q1, 2), round(q3, 2), errors[(motif, name)]])
    sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sides", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--cells", nargs="+", type=int, default=[4, 16])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--launches", type=int, default=30)
    parser.add_argument("--runs", type=int, default=1, help="Repeat the whole sweep; the CSV keeps a run column")
    parser.add_argument("--flush-l2", action="store_true",
                        help="Flush L2 cache (64 MiB buffer) before each timed launch to measure DRAM-bound speed")
    parser.add_argument("--compile-mode", default="default", choices=["default", "max-autotune-no-cudagraphs"],
                        help="torch.compile mode for the PyTorch baselines")
    args = parser.parse_args()
    if args.rounds < 2 or args.launches < 1 or args.runs < 1 or any(
        s < 1 or n < 1 or n % s for n in args.sides for s in args.cells
    ):
        parser.error("Need positive sizes, cell sizes dividing each side, >=2 rounds, >=1 launch and >=1 run")
    torch.manual_seed(21)
    torch.backends.cudnn.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, triton.__version__, file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["run", "image_side", "cell_size", "motif", "method", "median_us", "q1_us", "q3_us",
                     "max_abs_error"])
    for run in range(1, args.runs + 1):
        for side in args.sides:
            for size in args.cells:
                benchmark(run, side, size, args.rounds, args.launches, writer, args.flush_l2, args.compile_mode)
