"""Compare steady-state single-image synthesis with shared gradients and sample positions."""
import argparse
import csv
import random
import statistics
import sys

import torch
import torch.nn.functional as F
import triton

from manage_kernel import build_perlin_transpose_conv
from phase_kernel import phase_table, radial_weights, render


def methods(side, size, radial):
    cells = side // size
    grid = F.normalize(torch.randn(1, 2, cells + 1, cells + 1, device="cuda"), dim=1)
    layer = build_perlin_transpose_conv(size).cuda().eval()
    axis = torch.arange(size, device="cuda") / size
    def fade(t):
        return t * t * (3 - 2 * t)
    tile = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
    local = tile.reshape(1, size * size, 1, 2)
    fr, fc = fade(local).unbind(-1)
    if radial:
        weights = radial_weights(layer.weight)
        table = phase_table(weights)
        reference = F.conv_transpose2d(grid, weights, stride=size, padding=size)[0, 0, :-1, :-1]

        def radial_tasptz(g):
            corners = F.unfold(g, (2, 2)).reshape(2, 4, cells * cells).permute(1, 2, 0)
            out = 0
            for i, (sr, sc) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                dr = local[..., 0] - sr
                dc = local[..., 1] - sc
                br = fr if sr else (1 - fr)
                bc = fc if sc else (1 - fc)
                blend = br * bc * torch.cos(2 * torch.pi * torch.sqrt(dr * dr + dc * dc))
                out = out + blend * (corners[i, :, 0] * dr + corners[i, :, 1] * dc)
            return out.reshape(size, size, cells, cells).permute(2, 0, 3, 1).reshape(side, side)

        return grid, reference, {
            "radial_tasptz": torch.compile(radial_tasptz, fullgraph=True, dynamic=False),
            "radial_direct": lambda g: render(g, table, tabulated=False, direct_radial=True),
            "radial_table": lambda g: render(g, table),
        }
    row, col = axis[:, None], axis[None, :]
    wr, wc = 1 - fade(row), 1 - fade(col)
    dense = tile.repeat(cells, cells, 1)
    dense_weights = fade(dense)
    shifts = [local.new_tensor(pair) for pair in ((0, 0), (0, 1), (1, 0), (1, 1))]
    table = phase_table(layer.weight)

    def conv(g):
        return layer(g)[0, 0, :side, :side]

    def defossez(g):
        gr, gc = g[0, :, :, :, None, None].unbind()
        out = wr * wc * (gr[:-1, :-1] * row + gc[:-1, :-1] * col)
        out += (1-wr) * wc * (gr[1:, :-1] * (row-1) + gc[1:, :-1] * col)
        out += wr * (1-wc) * (gr[:-1, 1:] * row + gc[:-1, 1:] * (col-1))
        out += (1-wr) * (1-wc) * (gr[1:, 1:] * (row-1) + gc[1:, 1:] * (col-1))
        return out.permute(0, 2, 1, 3).reshape(side, side)

    def kantorov(g):
        grid_vectors = g[0].permute(1, 2, 0)
        def dot(i, j):
            corner = grid_vectors[i:i+cells, j:j+cells]
            repeated = corner.repeat_interleave(size, 0).repeat_interleave(size, 1)
            delta = torch.stack((dense[..., 0]-i, dense[..., 1]-j), dim=-1)
            return (repeated * delta).sum(-1)
        a = torch.lerp(dot(0, 0), dot(1, 0), dense_weights[..., 0])
        b = torch.lerp(dot(0, 1), dot(1, 1), dense_weights[..., 0])
        return torch.lerp(a, b, dense_weights[..., 1])

    def tasptz(g):
        corners = F.unfold(g, (2, 2)).reshape(2, 4, cells*cells).permute(1, 2, 0)
        dots = [(corners[i] * (local - shift)).sum(-1) for i, shift in enumerate(shifts)]
        values = torch.lerp(torch.lerp(dots[0], dots[1], fc), torch.lerp(dots[2], dots[3], fc), fr)
        return values.reshape(size, size, cells, cells).permute(2, 0, 3, 1).reshape(side, side)

    functions = {f.__name__: torch.compile(f, fullgraph=True, dynamic=False) for f in (conv, defossez, kantorov, tasptz)}
    functions["direct"] = lambda g: render(g, table, tabulated=False)
    functions["table"] = lambda g: render(g, table)
    return grid, defossez(grid), functions


@torch.inference_mode()
def benchmark(side, size, rounds, launches, writer, radial=False, flush_l2=False):
    grid, reference, functions = methods(side, size, radial)
    times = {name: [] for name in functions}
    errors = {}
    for name, function in functions.items():
        output = function(grid)
        torch.testing.assert_close(output, reference, rtol=0, atol=2e-6)
        errors[name] = (output-reference).abs().max().item()
    flush_buf = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda") if flush_l2 else None
    graphs = {}
    for name, function in functions.items():
        for _ in range(3):
            function(grid)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if flush_l2:
                captured = function(grid)
            else:
                for _ in range(launches):
                    captured = function(grid)
        graphs[name] = graph
    torch.cuda.synchronize()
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
                times[name].append(1000 * elapsed_ms / launches)
            else:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graphs[name].replay()
                end.record()
                end.synchronize()
                times[name].append(1000 * start.elapsed_time(end) / launches)
    for name, samples in times.items():
        q1, _, q3 = statistics.quantiles(samples, method="inclusive")
        writer.writerow([side, size, name, round(statistics.median(samples), 2),
                         round(q1, 2), round(q3, 2), errors[name]])
    sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sides", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--cells", nargs="+", type=int, default=[4, 16])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--launches", type=int, default=30)
    parser.add_argument("--radial", action="store_true", help="Compare tabulated and analytic ripple motifs")
    parser.add_argument("--flush-l2", action="store_true",
                        help="Flush L2 cache (64 MiB buffer) before each timed launch to measure DRAM-bound speed")
    args = parser.parse_args()
    if args.rounds < 2 or args.launches < 1 or any(
        s < 1 or n < 1 or n % s for n in args.sides for s in args.cells
    ):
        parser.error("Need positive sizes, cell sizes dividing each side, >=2 rounds and >=1 launch")
    torch.manual_seed(21)
    torch.backends.cudnn.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, triton.__version__, file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["image_side", "cell_size", "method", "median_us", "q1_us", "q3_us", "max_abs_error"])
    for side in args.sides:
        for size in args.cells:
            benchmark(side, size, args.rounds, args.launches, writer, args.radial, args.flush_l2)
