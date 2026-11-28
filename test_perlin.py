"""Consistency and edge-case tests across NumPy, PyTorch, and Triton implementations."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from classical_method import create_cell_template, perlin_classical
from manage_gradient_grid import build_random_gradient_grid
from manage_kernel import (
    build_centered_smoothstep_kernel,
    build_offset_field,
    build_perlin_kernel,
    build_perlin_transpose_conv,
)
from smoothstep_functions import fade


def test_vectorized_kernel_matches_reference_loops():
    cell_size = 16
    size = 2 * cell_size + 1

    expected_window = np.zeros((size, size), dtype=np.float32)
    expected_offset = np.zeros((2, size, size), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            tx = 1.0 - abs(i - cell_size) / cell_size
            ty = 1.0 - abs(j - cell_size) / cell_size
            expected_window[i, j] = fade(tx) * fade(ty)
            expected_offset[0, i, j] = (i - cell_size) / cell_size
            expected_offset[1, i, j] = (j - cell_size) / cell_size

    np.testing.assert_array_equal(build_centered_smoothstep_kernel(cell_size), expected_window)
    np.testing.assert_array_equal(build_offset_field(cell_size), expected_offset)
    kernel = build_perlin_kernel(cell_size)
    assert isinstance(kernel, np.ndarray)
    assert kernel.shape == (1, 2, size, size)


def test_custom_scalar_smoothstep_fallback():
    def scalar_linear(t: float) -> float:
        return 0.0 if t <= 0.0 else float(t)

    window = build_centered_smoothstep_kernel(4, smoothstep_fn=scalar_linear)
    assert window.shape == (9, 9)
    assert window[4, 4] == pytest.approx(1.0)
    assert window[0, 4] == pytest.approx(0.0)


def test_classical_matches_transpose_conv():
    torch.manual_seed(7)
    cell_size = 12
    gradients = build_random_gradient_grid(height=6, width=8, normalize=True)
    norms = gradients.norm(dim=1)
    torch.testing.assert_close(norms, torch.ones_like(norms), rtol=0, atol=1e-6)

    layer = build_perlin_transpose_conv(cell_size)
    with torch.inference_mode():
        conv_out = layer(gradients)[0, 0, :-1, :-1].numpy()

    offset_cell = create_cell_template(cell_size)
    cell_weights = fade(offset_cell)
    grad_np = gradients[0].permute(1, 2, 0).numpy()
    classical_out = perlin_classical(grad_np, offset_cell, cell_weights)

    np.testing.assert_allclose(classical_out, conv_out, rtol=0, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton tests")
def test_triton_matches_conv_and_edge_tolerance():
    from phase_kernel import phase_table, radial_weights, render

    torch.manual_seed(21)
    for cell_size in (1, 4, 16, 23, 130):
        gradients = build_random_gradient_grid(height=5, width=7, normalize=True).cuda()
        layer = build_perlin_transpose_conv(cell_size).cuda().eval()
        with torch.inference_mode():
            ref = layer(gradients)[0, 0, :-1, :-1]
            table = phase_table(layer.weight)
            out_tab = render(gradients, table, tabulated=True)
            out_dir = render(gradients, table, tabulated=False)
            torch.testing.assert_close(out_tab, ref, rtol=0, atol=2e-6)
            torch.testing.assert_close(out_dir, ref, rtol=0, atol=2e-6)

            r_weights = radial_weights(layer.weight)
            r_ref = F.conv_transpose2d(gradients, r_weights, stride=cell_size, padding=cell_size)[0, 0, :-1, :-1]
            r_table = phase_table(r_weights)
            r_tab = render(gradients, r_table, tabulated=True)
            r_dir = render(gradients, r_table, tabulated=False, direct_radial=True)
            torch.testing.assert_close(r_tab, r_ref, rtol=0, atol=2e-6)
            torch.testing.assert_close(r_dir, r_ref, rtol=0, atol=2e-6)

    # Edge rounding tolerance
    w = build_perlin_transpose_conv(8).weight.detach().clone()
    w[:, :, 0, :] = 1e-8
    _ = phase_table(w)  # tiny rounding dust tolerated by default edge_atol=1e-6
    with pytest.raises(ValueError, match="zero-valued outer edges"):
        phase_table(w, edge_atol=0.0)
    w[:, :, 0, :] = 1e-3
    with pytest.raises(ValueError, match="zero-valued outer edges"):
        phase_table(w)


def test_quiver_uses_col_as_horizontal_and_row_as_vertical(monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import visualization

    captured = {}

    def fake_quiver(x, y, u, v, **kwargs):
        captured["x"], captured["y"], captured["u"], captured["v"] = x, y, u, v

    monkeypatch.setattr(plt, "quiver", fake_quiver)
    monkeypatch.setattr(plt, "show", lambda: None)

    field = build_offset_field(4)
    visualization.visualize_vector_field_quiver(field)
    # Channel 0 is row offset (vertical -> v); channel 1 is col offset (horizontal -> u)
    np.testing.assert_array_equal(captured["v"], field[0])
    np.testing.assert_array_equal(captured["u"], field[1])
    plt.close("all")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton tests")
def test_learned_motif_generalizes_and_renders_with_table():
    """Motifs learned through the differentiable convolution keep their properties on unseen gradient
    grids, and the learned weights render identically through the Triton table."""
    from learn_motif import (cell_variance, cubic_weights, fit_motif, held_out_metrics, oriented_band,
                             random_gradients, synthesize)
    from phase_kernel import phase_table, render

    size, cells = 16, 8
    target = oriented_band(size * cells, period=12, degrees=30, width=0.025, device="cuda")
    learned = fit_motif(target, size, cells, steps=200, batch=8)
    metrics = held_out_metrics({"cubic": cubic_weights(size, "cuda"), "learned": learned}, target, cells)
    assert metrics["learned"][0] < 0.1 * metrics["cubic"][0]
    variance = cell_variance(learned)
    assert variance.min() / variance.max() > 0.5

    with torch.inference_mode():
        grid = random_gradients(1, 5, torch.Generator(device="cuda").manual_seed(4))
        torch.testing.assert_close(render(grid, phase_table(learned)), synthesize(grid, learned)[0],
                                   rtol=0, atol=2e-6)
