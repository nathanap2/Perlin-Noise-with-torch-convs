"""Generate the motif comparison and check both rows against PyTorch."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn.functional import conv_transpose2d, normalize

from manage_kernel import build_perlin_transpose_conv
from phase_kernel import phase_table, radial_weights, render


@torch.inference_mode()
def main():
    size = 23
    torch.manual_seed(21)
    grid = normalize(torch.randn(1, 2, 8, 13, device="cuda"), dim=1)
    standard = build_perlin_transpose_conv(size).cuda().weight
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 2]})
    for panels, weights, label in zip(axes, (standard, radial_weights(standard)), ("Cubic Perlin", "Radial ripple")):
        texture = render(grid, phase_table(weights))
        reference = conv_transpose2d(grid, weights, stride=size, padding=size)[0, 0, :-1, :-1]
        torch.testing.assert_close(texture, reference, rtol=0, atol=2e-6)
        for idx, (panel, data) in enumerate(zip(panels, (*weights[:, 0], texture))):
            limit = 0.6 if idx == 2 else 0.28
            panel.imshow(data.cpu(), cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
            panel.set_xticks([])
            panel.set_yticks([])
        panels[0].set_ylabel(label, fontsize=13)
    for panel, title in zip(axes[0], ("Row motif", "Column motif", "Same gradient grid")):
        panel.set_title(title)
    fig.savefig("motifs.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
