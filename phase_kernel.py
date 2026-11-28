"""Single-octave synthesis on a regular grid. Channel order is (row, column)."""
import torch
import triton
import triton.language as tl


def phase_table(weight, *, edge_atol=1e-6):
    """Split two centered motifs with zero outer edges into four corner contributions (differentiable slicing)."""
    if weight.ndim != 4 or weight.shape[:2] != (2, 1):
        raise ValueError("Expected ConvTranspose2d weights shaped (2, 1, 2*s+1, 2*s+1)")
    side = weight.shape[-1]
    if side != weight.shape[-2] or side % 2 != 1 or side < 3:
        raise ValueError("Motifs must be square with positive integer radius")
    if edge_atol < 0:
        raise ValueError("edge_atol must be non-negative")
    motifs = weight[:, 0]
    outer_max = max(
        motifs[:, [0, -1], :].abs().max().item(),
        motifs[:, :, [0, -1]].abs().max().item(),
    )
    if outer_max > edge_atol:
        raise ValueError(
            f"Four-corner synthesis requires zero-valued outer edges (max abs edge={outer_max:.3e} > {edge_atol:.3e})"
        )
    size = side // 2
    return torch.stack([
        motifs[:, row:row + size, col:col + size]
        for row in (size, 0) for col in (size, 0)
    ]).contiguous()


def radial_weights(weight):
    """Apply the figure's radial cosine to both components of a centered motif."""
    size = weight.shape[-1] // 2
    axis = torch.arange(-size, size + 1, device=weight.device) / size
    row, col = torch.meshgrid(axis, axis, indexing="ij")
    return weight * torch.cos(2 * torch.pi * (row.square() + col.square()).sqrt())


@triton.jit
def _synthesize_2d(
    grad, table, image,
    rows: tl.constexpr, cols: tl.constexpr, size: tl.constexpr,
    size_p2: tl.constexpr, block_cells: tl.constexpr, tile_pr: tl.constexpr,
    is_pow2: tl.constexpr, tabulated: tl.constexpr, radial: tl.constexpr,
):
    nc = cols - 1
    pr_blocks: tl.constexpr = (size + tile_pr - 1) // tile_pr
    pid_y = tl.program_id(1)
    cr = pid_y // pr_blocks
    pr_start = (pid_y - cr * pr_blocks) * tile_pr
    cc = tl.program_id(0) * block_cells + tl.arange(0, block_cells)
    valid_c = cc < nc
    node = cr * cols + cc
    stride_ch = rows * cols
    ss: tl.constexpr = size * size

    # Load each cell's 4 corner gradients once and reuse across `tile_pr` rows and `size` columns.
    gr00 = tl.load(grad + node, mask=valid_c, other=0.0, eviction_policy="evict_last")[:, None]
    gc00 = tl.load(grad + stride_ch + node, mask=valid_c, other=0.0, eviction_policy="evict_last")[:, None]
    gr01 = tl.load(grad + node + 1, mask=valid_c, other=0.0, eviction_policy="evict_last")[:, None]
    gc01 = tl.load(grad + stride_ch + node + 1, mask=valid_c, other=0.0, eviction_policy="evict_last")[:, None]
    gr10 = tl.load(grad + node + cols, mask=valid_c, other=0.0, eviction_policy="evict_last")[:, None]
    gc10 = tl.load(grad + stride_ch + node + cols, mask=valid_c, other=0.0, eviction_policy="evict_last")[:, None]
    gr11 = tl.load(grad + node + cols + 1, mask=valid_c, other=0.0, eviction_policy="evict_last")[:, None]
    gc11 = tl.load(grad + stride_ch + node + cols + 1, mask=valid_c, other=0.0, eviction_policy="evict_last")[:, None]

    pc = tl.arange(0, size_p2)
    width = nc * size
    out_cols = cc[:, None] * size + pc[None, :]
    if is_pow2:
        valid_out = valid_c[:, None]
    else:
        valid_pc = pc < size
        valid_out = valid_c[:, None] & valid_pc[None, :]
    base_row = cr * size + pr_start

    if not tabulated:
        inv_size = 1.0 / size
        v = pc * inv_size
        b = v * v * (3.0 - 2.0 * v)
        b0 = (1.0 - b)[None, :]
        b1 = b[None, :]
        v0 = v[None, :]
        v1 = (v - 1.0)[None, :]

    for k in tl.static_range(tile_pr):
        pr = pr_start + k
        if (size % tile_pr == 0) or (pr < size):
            if tabulated:
                phase = pr * size + pc
                if is_pow2:
                    wr00 = tl.load(table + 0 * ss + phase, eviction_policy="evict_last")[None, :]
                    wc00 = tl.load(table + 1 * ss + phase, eviction_policy="evict_last")[None, :]
                    wr01 = tl.load(table + 2 * ss + phase, eviction_policy="evict_last")[None, :]
                    wc01 = tl.load(table + 3 * ss + phase, eviction_policy="evict_last")[None, :]
                    wr10 = tl.load(table + 4 * ss + phase, eviction_policy="evict_last")[None, :]
                    wc10 = tl.load(table + 5 * ss + phase, eviction_policy="evict_last")[None, :]
                    wr11 = tl.load(table + 6 * ss + phase, eviction_policy="evict_last")[None, :]
                    wc11 = tl.load(table + 7 * ss + phase, eviction_policy="evict_last")[None, :]
                else:
                    wr00 = tl.load(table + 0 * ss + phase, mask=valid_pc, other=0.0, eviction_policy="evict_last")[None, :]
                    wc00 = tl.load(table + 1 * ss + phase, mask=valid_pc, other=0.0, eviction_policy="evict_last")[None, :]
                    wr01 = tl.load(table + 2 * ss + phase, mask=valid_pc, other=0.0, eviction_policy="evict_last")[None, :]
                    wc01 = tl.load(table + 3 * ss + phase, mask=valid_pc, other=0.0, eviction_policy="evict_last")[None, :]
                    wr10 = tl.load(table + 4 * ss + phase, mask=valid_pc, other=0.0, eviction_policy="evict_last")[None, :]
                    wc10 = tl.load(table + 5 * ss + phase, mask=valid_pc, other=0.0, eviction_policy="evict_last")[None, :]
                    wr11 = tl.load(table + 6 * ss + phase, mask=valid_pc, other=0.0, eviction_policy="evict_last")[None, :]
                    wc11 = tl.load(table + 7 * ss + phase, mask=valid_pc, other=0.0, eviction_policy="evict_last")[None, :]
                acc = (
                    gr00 * wr00 + gc00 * wc00
                    + gr01 * wr01 + gc01 * wc01
                    + gr10 * wr10 + gc10 * wc10
                    + gr11 * wr11 + gc11 * wc11
                )
            else:
                u = pr * inv_size
                a = u * u * (3.0 - 2.0 * u)
                a0, a1 = 1.0 - a, a
                u0, u1 = u, u - 1.0
                if radial:
                    w00 = a0 * b0 * tl.cos(6.283185307179586 * tl.sqrt(u0 * u0 + v0 * v0))
                    w01 = a0 * b1 * tl.cos(6.283185307179586 * tl.sqrt(u0 * u0 + v1 * v1))
                    w10 = a1 * b0 * tl.cos(6.283185307179586 * tl.sqrt(u1 * u1 + v0 * v0))
                    w11 = a1 * b1 * tl.cos(6.283185307179586 * tl.sqrt(u1 * u1 + v1 * v1))
                    acc = (
                        w00 * (gr00 * u0 + gc00 * v0)
                        + w01 * (gr01 * u0 + gc01 * v1)
                        + w10 * (gr10 * u1 + gc10 * v0)
                        + w11 * (gr11 * u1 + gc11 * v1)
                    )
                else:
                    acc = (
                        (a0 * b0) * (gr00 * u0 + gc00 * v0)
                        + (a0 * b1) * (gr01 * u0 + gc01 * v1)
                        + (a1 * b0) * (gr10 * u1 + gc10 * v0)
                        + (a1 * b1) * (gr11 * u1 + gc11 * v1)
                    )
            tl.store(image + (base_row + k) * width + out_cols, acc, mask=valid_out)


@triton.jit
def _synthesize_1d(grad, table, image, rows: tl.constexpr, cols: tl.constexpr,
                   size: tl.constexpr, tabulated: tl.constexpr, radial: tl.constexpr, block: tl.constexpr):
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    width = (cols - 1) * size
    valid = pixel < (rows - 1) * size * width
    row = pixel // width
    col = pixel - row * width
    cell_r = row // size
    cell_c = col // size
    pr = row - cell_r * size
    pc = col - cell_c * size
    node = cell_r * cols + cell_c
    phase = pr * size + pc
    if not tabulated:
        inv_size = 1.0 / size
        u, v = pr * inv_size, pc * inv_size
        a, b = u * u * (3.0 - 2.0 * u), v * v * (3.0 - 2.0 * v)
    value = tl.zeros((block,), dtype=tl.float32)
    stride_ch = rows * cols
    ss = size * size
    for i in tl.static_range(2):
        for j in tl.static_range(2):
            corner = node + i * cols + j
            gr = tl.load(grad + corner, mask=valid, other=0.0, eviction_policy="evict_last")
            gc = tl.load(grad + stride_ch + corner, mask=valid, other=0.0, eviction_policy="evict_last")
            if tabulated:
                offset = (2 * i + j) * 2 * ss + phase
                wr = tl.load(table + offset, mask=valid, other=0.0, eviction_policy="evict_last")
                wc = tl.load(table + offset + ss, mask=valid, other=0.0, eviction_policy="evict_last")
                value += gr * wr + gc * wc
            else:
                blend = (a if i else 1.0 - a) * (b if j else 1.0 - b)
                if radial:
                    dr, dc = u - i, v - j
                    blend *= tl.cos(6.283185307179586 * tl.sqrt(dr * dr + dc * dc))
                value += blend * (gr * (u - i) + gc * (v - j))
    tl.store(image + pixel, value, mask=valid)


def _select_2d_tile(nr, nc, size):
    size_p2 = triton.next_power_of_2(size)
    target_pixels = 512 if (nr * size * nc * size) >= 512 * 512 else 256
    block_cells = max(1, min(triton.next_power_of_2(nc), target_pixels // size_p2))
    # Cap tile_pr at 2 for larger cells to keep enough threadblocks for latency hiding across SMs.
    tile_pr = min(size, 2 if size >= 16 else 4)
    while tile_pr > 1:
        n_progs = triton.cdiv(nc, block_cells) * nr * triton.cdiv(size, tile_pr)
        if n_progs >= 256:
            break
        tile_pr //= 2
    return size_p2, block_cells, tile_pr


def render(gradients, table, *, tabulated=True, direct_radial=False):
    """Render one contiguous CUDA float32 grid, shape (1, 2, rows, cols), for inference."""
    if direct_radial and tabulated:
        raise ValueError("direct_radial selects the analytic renderer; set tabulated=False")
    if gradients.ndim != 4 or gradients.shape[:2] != (1, 2) or min(gradients.shape[-2:]) < 2:
        raise ValueError("Expected a single two-channel grid with at least 2 x 2 nodes")
    if table.ndim != 4 or table.shape[:2] != (4, 2) or table.shape[2] != table.shape[3] or not table.shape[2]:
        raise ValueError("Expected phase_table output of shape (4, 2, size, size)")
    if gradients.device != table.device or not gradients.is_cuda:
        raise ValueError("Grid and table must share a CUDA device")
    if any(t.dtype != torch.float32 or not t.is_contiguous() for t in (gradients, table)):
        raise ValueError("Grid and table must be contiguous float32 tensors")
    if torch.is_grad_enabled() and (gradients.requires_grad or table.requires_grad):
        raise ValueError("Triton rendering supports forward inference only")
    rows, cols = gradients.shape[-2:]
    size = table.shape[-1]
    nr, nc = rows - 1, cols - 1
    image = gradients.new_empty((nr * size, nc * size))
    with torch.cuda.device(gradients.device):
        if size <= 128:
            size_p2, block_cells, tile_pr = _select_2d_tile(nr, nc, size)
            grid = (triton.cdiv(nc, block_cells), nr * triton.cdiv(size, tile_pr))
            _synthesize_2d[grid](
                gradients, table, image, rows, cols, size,
                size_p2, block_cells, tile_pr, (size_p2 == size),
                tabulated, direct_radial,
                num_warps=4,
            )
        else:
            block = 512
            _synthesize_1d[(triton.cdiv(image.numel(), block),)](
                gradients, table, image, rows, cols, size, tabulated, direct_radial, block
            )
    return image
