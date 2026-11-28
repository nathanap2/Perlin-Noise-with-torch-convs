"""Learn the two motifs of a transposed convolution so that its noise matches a target power spectrum.

The transposed convolution is differentiable as it stands: its motifs are ordinary weights. Every step
draws fresh random gradient grids, so the motifs learn a property of the noise, not of one image.
A second term flattens the variance inside a cell, which the averaged spectrum cannot see.
The learned weights are then rendered with phase_table and the Triton kernel.
"""
import math

import torch
import torch.nn.functional as F

from manage_kernel import build_perlin_kernel
from phase_kernel import phase_table


def edge_mask(size, device):
    """Ones inside the motif window, zeros on its outer edge (required by four-corner synthesis)."""
    mask = torch.ones(2 * size + 1, 2 * size + 1, device=device)
    mask[[0, -1], :] = 0
    mask[:, [0, -1]] = 0
    return mask


def cubic_weights(size, device):
    return torch.from_numpy(build_perlin_kernel(size)).permute(1, 0, 2, 3).to(device)


def random_gradients(batch, cells, generator):
    shape = (batch, 2, cells + 1, cells + 1)
    return F.normalize(torch.randn(shape, generator=generator, device=generator.device), dim=1)


def synthesize(gradients, weight):
    size = weight.shape[-1] // 2
    return F.conv_transpose2d(gradients, weight, stride=size, padding=size)[:, 0, :-1, :-1]


def power_spectrum(images):
    """Batch-averaged periodogram with a Hann window, normalized to unit total power."""
    n = images.shape[-1]
    hann = torch.hann_window(n, periodic=False, device=images.device)
    centered = images - images.mean(dim=(-2, -1), keepdim=True)
    spectrum = torch.fft.fft2(centered * hann[:, None] * hann[None, :]).abs().square().mean(0)
    return spectrum / spectrum.sum()


def oriented_band(n, period, degrees, width, device):
    """Two Gaussian blobs at +-1/period cycles per pixel along `degrees` (0 = along columns)."""
    freq = torch.fft.fftfreq(n, device=device)
    fr, fc = torch.meshgrid(freq, freq, indexing="ij")
    angle = math.radians(degrees)
    cr, cc = math.sin(angle) / period, math.cos(angle) / period
    target = sum(torch.exp(-((fr - s * cr) ** 2 + (fc - s * cc) ** 2) / (2 * width ** 2)) for s in (1, -1))
    return target / target.sum()


def spectral_loss(spectrum, target):
    # A deep floor keeps faint broadband power visible: with a shallow one, isolated spikes in the motif
    # can flatten the in-cell variance while leaking power all over the spectrum.
    floor = 1e-4 * target.max()
    return (torch.log(spectrum + floor) - torch.log(target + floor)).square().mean()


def out_of_band_power(spectrum, target):
    """Share of the (unit-total) spectrum where the target is below a thousandth of its peak."""
    return spectrum[target < 1e-3 * target.max()].sum()


def cell_variance(weight):
    """Exact variance at each position of a cell, for unit gradients with uniform direction (E[g g^T] = I/2)."""
    return 0.5 * phase_table(weight).square().sum(dim=(0, 1))


def lattice_modulation(weight):
    """Squared coefficient of variation of the in-cell variance: 0 when no position is special."""
    variance = cell_variance(weight)
    return (variance.std() / variance.mean()).square()


def spectral_synthesis(batch, target, generator):
    """Exemplars drawn from the target spectrum itself: filtered white noise, no lattice."""
    n = target.shape[-1]
    white = torch.randn((batch, n, n), generator=generator, device=generator.device)
    return torch.fft.ifft2(torch.fft.fft2(white) * target.sqrt()).real


def fit_motif(target, size, cells, steps, stationarity=1.0, batch=16, lr=0.02, seed=0):
    device = target.device
    generator = torch.Generator(device=device).manual_seed(seed)
    mask = edge_mask(size, device)
    raw = cubic_weights(size, device).clone().requires_grad_()
    optimizer = torch.optim.Adam([raw], lr=lr)
    for _ in range(steps):
        weight = raw * mask
        noise = synthesize(random_gradients(batch, cells, generator), weight)
        loss = spectral_loss(power_spectrum(noise), target) + stationarity * lattice_modulation(weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (raw * mask).detach()


def held_out_metrics(weight_by_name, target, cells, batch=16, seed=1):
    """(spectral loss, out-of-band power) on unseen gradient grids, and for exemplars drawn from the target."""
    generator = torch.Generator(device=target.device).manual_seed(seed)
    gradients = random_gradients(batch, cells, generator)
    spectra = {name: power_spectrum(synthesize(gradients, w)) for name, w in weight_by_name.items()}
    spectra["target exemplars"] = power_spectrum(spectral_synthesis(batch, target, generator))
    return {name: (spectral_loss(p, target).item(), out_of_band_power(p, target).item())
            for name, p in spectra.items()}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from phase_kernel import render

    device = "cuda"
    size, cells = 16, 16
    target = oriented_band(size * cells, period=12, degrees=30, width=0.025, device=device)
    cubic = cubic_weights(size, device)
    motifs = {"cubic Perlin": cubic,
              "spectrum only": fit_motif(target, size, cells, steps=600, stationarity=0.0),
              "spectrum + flat variance": fit_motif(target, size, cells, steps=600)}
    print(f"{'held out':26s} {'spectral loss':>14s} {'out-of-band power':>18s} {'in-cell variance min/max':>25s}")
    for name, (loss, leak) in held_out_metrics(motifs, target, cells).items():
        ratio = ""
        if name in motifs:
            variance = cell_variance(motifs[name])
            ratio = f"{(variance.min() / variance.max()).item():.3f}"
        print(f"{name:26s} {loss:14.4f} {leak:18.4f} {ratio:>25s}")

    with torch.inference_mode():
        view = 24
        generator = torch.Generator(device=device).manual_seed(2)
        grid = random_gradients(1, view, generator)
        textures = {"Target: filtered white noise":
                    spectral_synthesis(1, oriented_band(size * view, 12, 30, 0.025, device), generator)[0]}
        for name, weight in motifs.items():
            image = render(grid, phase_table(weight))
            torch.testing.assert_close(image, synthesize(grid, weight)[0], rtol=0, atol=2e-6)
            textures[name[0].upper() + name[1:]] = image

    fig = plt.figure(figsize=(13, 7.4), constrained_layout=True)
    layout = fig.add_gridspec(2, 4)

    def show(panel, image, title):
        limit = image.abs().max().item()
        panel.imshow(image.cpu(), cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        panel.set_title(title)
        panel.set_xticks([])
        panel.set_yticks([])

    for column, (title, image) in enumerate(textures.items()):
        show(fig.add_subplot(layout[0, column]), image, title)
    flat = motifs["spectrum + flat variance"]
    show(fig.add_subplot(layout[1, 0]), flat[0, 0], "Row motif (flat variance)")
    show(fig.add_subplot(layout[1, 1]), flat[1, 0], "Column motif (flat variance)")

    n = size * cells
    generator = torch.Generator(device=device).manual_seed(3)
    with torch.inference_mode():
        gradients = random_gradients(64, cells, generator)
        spectra = {"Target": target}
        spectra.update({name: power_spectrum(synthesize(gradients, w)) for name, w in motifs.items()})
    # Profile through the origin along the band direction.
    steps = torch.arange(-n // 4, n // 4 + 1)
    angle = math.radians(30)
    dr, dc = torch.round(steps * math.sin(angle)), torch.round(steps * math.cos(angle))
    rows, cols = dr.long() % n, dc.long() % n
    radius = torch.sign(steps) * torch.hypot(dr, dc) / n
    profile = fig.add_subplot(layout[1, 2:])
    for label, spectrum in spectra.items():
        profile.plot(radius, spectrum.cpu()[rows, cols], label=label)
    profile.set_xlabel("frequency along the band direction (cycles / pixel)")
    profile.set_title("Power spectrum profile (64 unseen gradient grids)")
    profile.legend()
    fig.savefig("learned_motif.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
