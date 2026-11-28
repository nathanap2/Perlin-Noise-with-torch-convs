"""Single-octave synthesis on a regular grid. Channel order is (row, column)."""
import torch
import triton
import triton.language as tl


def phase_table(weight):
    """Split two centered motifs with zero outer edges into four corner contributions."""
    if weight.ndim != 4 or weight.shape[:2] != (2, 1):
        raise ValueError("Expected ConvTranspose2d weights shaped (2, 1, 2*s+1, 2*s+1)")
    side = weight.shape[-1]
    if side != weight.shape[-2] or side % 2 != 1 or side < 3:
        raise ValueError("Motifs must be square with positive integer radius")
    motifs = weight.detach()[:, 0]
    if motifs[:, [0, -1], :].any() or motifs[:, :, [0, -1]].any():
        raise ValueError("Four-corner synthesis requires zero-valued outer edges")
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
def _synthesize(grad, table, image, rows: tl.constexpr, cols: tl.constexpr,
                size: tl.constexpr, tabulated: tl.constexpr, radial: tl.constexpr, block: tl.constexpr):
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    width = (cols - 1) * size
    valid = pixel < (rows - 1) * size * width
    row, col = pixel // width, pixel % width
    node = (row // size) * cols + col // size
    phase = (row % size) * size + col % size
    if not tabulated:
        u, v = (row % size) / size, (col % size) / size
        a, b = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    value = tl.full((block,), 0, tl.float32)
    for i in tl.static_range(2):
        for j in tl.static_range(2):
            corner = node + i * cols + j
            gr = tl.load(grad + corner, mask=valid, other=0)
            gc = tl.load(grad + rows * cols + corner, mask=valid, other=0)
            if tabulated:
                offset = (2 * i + j) * 2 * size * size + phase
                wr = tl.load(table + offset)
                wc = tl.load(table + offset + size * size)
                value += gr * wr + gc * wc
            else:
                blend = (a if i else 1 - a) * (b if j else 1 - b)
                if radial:
                    dr, dc = u - i, v - j
                    blend *= tl.cos(6.283185307179586 * tl.sqrt(dr * dr + dc * dc))
                value += blend * (gr * (u - i) + gc * (v - j))
    tl.store(image + pixel, value, mask=valid)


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
    image = gradients.new_empty(((rows - 1) * size, (cols - 1) * size))
    with torch.cuda.device(gradients.device):
        _synthesize[(triton.cdiv(image.numel(), 256),)](
            gradients, table, image, rows, cols, size, tabulated, direct_radial, 256)
    return image
