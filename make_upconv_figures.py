"""Figures for the intuitive part of the README: up-convolution of scalars, the projector picture,
and Perlin noise as the sum of two scalar up-convolutions. Each figure is checked against PyTorch."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from manage_kernel import build_centered_smoothstep_kernel, build_perlin_kernel

RED, BLUE = np.array([0.80, 0.15, 0.15]), np.array([0.13, 0.35, 0.75])


def input_values(n):
    rng = np.random.default_rng(5)
    return np.round(rng.uniform(-1, 1, (n, n)), 1).astype(np.float32)


def upconv(values, kernel, stride, padding=0):
    out = F.conv_transpose2d(torch.from_numpy(values)[None, None], torch.from_numpy(kernel)[None, None],
                             stride=stride, padding=padding)
    return out[0, 0].numpy()


def upconv_animation(n=4, size=10):
    """Each input value stamps a scaled copy of the kernel; copies are `size` pixels apart and add up."""
    values = input_values(n)
    kernel = build_centered_smoothstep_kernel(size)
    side = (n + 1) * size + 1
    output = np.zeros((side, side), dtype=np.float32)
    fig = plt.figure(figsize=(9, 5.6), dpi=90)
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.75], height_ratios=[1, .62],
                            left=.03, right=.98, bottom=.03, top=.86, wspace=.12, hspace=.25)
    ax_in, ax_k, ax_out = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[:, 1])
    frames, durations = [], []
    centers = size + size * np.arange(n)

    def draw(active, show_stamp, title, hold, interior=False):
        for ax in (ax_in, ax_k, ax_out):
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        ax_in.imshow(values, cmap="RdBu_r", vmin=-1.6, vmax=1.6)
        for (r, c), v in np.ndenumerate(values):
            ax_in.text(c, r, f"{v:+.1f}", ha="center", va="center", fontsize=11)
        ax_in.set_title("Input: one value per node")
        ax_k.imshow(kernel, cmap="Greys", vmin=0, vmax=1.3)
        ax_k.set_title(f"Kernel: {2 * size + 1} × {2 * size + 1} px")
        ax_out.imshow(output, cmap="RdBu_r", vmin=-1, vmax=1)
        cy, cx = np.meshgrid(centers, centers, indexing="ij")
        ax_out.plot(cx.ravel(), cy.ravel(), "o", ms=3, color=".35")
        ax_out.set_title(f"Output: one stamp per node, {size} px apart")
        if active is not None:
            r, c = active
            ax_in.add_patch(Rectangle((c - .5, r - .5), 1, 1, fill=False, lw=3, ec="k"))
            ax_out.add_patch(Rectangle((c * size - .5, r * size - .5), 2 * size + 1, 2 * size + 1, fill=False,
                                       lw=2.5, ec="k", ls="-" if show_stamp else "--"))
            ax_out.plot(centers[c], centers[r], "o", ms=6, color="k")
        if interior:
            ax_out.add_patch(Rectangle((size - .5, size - .5), (n - 1) * size + 1, (n - 1) * size + 1,
                                       fill=False, lw=2, ec="k", ls="--"))
            ax_out.text(size, size - 2, "between the nodes, every pixel lies under four stamps", fontsize=10)
        fig.suptitle(title, fontsize=14)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
        durations.append(hold)

    draw(None, False, "Transposed convolution (up-convolution), stride = 10 px", 1500)
    for k, ((r, c), v) in enumerate(np.ndenumerate(values)):
        slow = k < 3
        draw((r, c), False, f"Value {v:+.1f} at node ({r}, {c}): scale the kernel by {v:+.1f}", 900 if slow else 250)
        output[r * size:r * size + 2 * size + 1, c * size:c * size + 2 * size + 1] += v * kernel
        draw((r, c), True, "... and add it to the output", 900 if slow else 250)
    np.testing.assert_allclose(output, upconv(values, kernel, size), rtol=0, atol=1e-6)
    draw(None, False, "Smoothstep kernel + random values = value noise", 3500, interior=True)
    frames[0].save("upconv.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    plt.close(fig)


def projector_figure(n=4, size=10):
    """A slide carrying the kernel shines through a sheet pierced at every node. Each hole is a pinhole
    camera projecting its own copy of the slide; its opening sets how bright that copy is."""
    values = input_values(n)
    kernel = build_centered_smoothstep_kernel(size)
    wall = upconv(values, kernel, size)
    pitch, d = 0.5, 4.0           # hole spacing on the sheet, slide-sheet and sheet-wall distance
    slide = 4 * pitch             # with equal distances, each copy spans two wall cells
    nodes = (np.arange(n) - (n - 1) / 2) * pitch
    fig = plt.figure(figsize=(11, 6), dpi=110)
    ax = fig.add_subplot(projection="3d", computed_zorder=False)

    def plane(x, extent, image, cmap, vmin, vmax, alpha=1.0):
        coords = np.linspace(-extent, extent, image.shape[0])
        y, z = np.meshgrid(-coords, coords[::-1])   # seen from the light, column 0 is on the left
        colors = plt.get_cmap(cmap)((image - vmin) / (vmax - vmin))
        colors[..., 3] = alpha
        ax.plot_surface(np.full_like(y, x), y, z, facecolors=colors, shade=False, rstride=1, cstride=1,
                        linewidth=0, antialiased=False)

    extent = (n + 1) * pitch * 2 / 2
    plane(2 * d, extent, wall, "RdBu_r", -1, 1)
    sheet = (n / 2 + 0.3) * pitch
    ax.add_collection3d(Poly3DCollection([[(d, -sheet, -sheet), (d, sheet, -sheet), (d, sheet, sheet), (d, -sheet, sheet)]],
                                         facecolor=".55", edgecolor=".3", alpha=.85))
    for (r, c), v in np.ndenumerate(values):
        y, z = -nodes[c], -nodes[r]
        h = 0.06 + 0.07 * abs(v)
        ax.add_collection3d(Poly3DCollection([[(d - .01, y - h, z - h), (d - .01, y + h, z - h),
                                               (d - .01, y + h, z + h), (d - .01, y - h, z + h)]],
                                             facecolor=".2" if v == 0 else RED if v > 0 else BLUE, edgecolor="k", lw=.4))
    for (r, c) in ((2, 1), (1, 3)):
        v = values[r, c]
        hole = np.array([d, -nodes[c], -nodes[r]])
        color = RED if v > 0 else BLUE
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        src = [np.array([0, s0 * slide / 2, s1 * slide / 2]) for s0, s1 in corners]
        dst = [hole + (hole - p) for p in src]
        incoming = [[src[i], src[(i + 1) % 4], hole] for i in range(4)]
        outgoing = [[dst[i], dst[(i + 1) % 4], hole] for i in range(4)]
        ax.add_collection3d(Poly3DCollection(incoming, facecolor=(1, .85, .3, .07), edgecolor=(.8, .6, .1, .45), lw=.6))
        ax.add_collection3d(Poly3DCollection(outgoing, facecolor=(*color, .10 + .12 * abs(v)), edgecolor=(*color, .5), lw=.6))
    plane(0, slide / 2, kernel, "Greys_r", -0.3, 1.0)
    ax.text(0, 0, slide / 2 + .45, "slide carrying\nthe kernel", ha="center", fontsize=11)
    ax.text(d, 0, sheet + .45, "sheet with one hole per node\n(opening = input value)", ha="center", fontsize=11)
    ax.text(2 * d, 0, extent + .45, "wall: the copies add up", ha="center", fontsize=11)
    ax.set_box_aspect((2.6, 1, 1), zoom=0.92)
    ax.view_init(elev=16, azim=-125)
    ax.set_axis_off()
    ax.set(xlim=(0, 2 * d), ylim=(-extent, extent), zlim=(-extent, extent))
    fig.text(.5, .3, "Red light counts as positive and blue as negative. "
             "A pinhole flips each copy, which leaves this symmetric kernel unchanged.",
             ha="center", fontsize=10, color=".3")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    ink = np.argwhere(np.asarray(image.convert("L")) < 250)     # 3D axes leave wide white margins
    (top, left), (bottom, right) = ink.min(0) - 12, ink.max(0) + 12
    image.crop((max(left, 0), max(top, 0), right, bottom)).save("projector.png")


def two_upconvs_figure(n=5, size=16):
    """Perlin noise as the sum of two scalar up-convolutions, one per gradient component."""
    rng = np.random.default_rng(11)
    angles = rng.uniform(0, 2 * np.pi, (n, n))
    grads = np.stack((np.sin(angles), np.cos(angles))).astype(np.float32)   # (row, column) components
    motifs = build_perlin_kernel(size)[0]                                  # (2, 2*size+1, 2*size+1)
    parts = [upconv(grads[i], motifs[i], size, padding=size) for i in range(2)]
    perlin = F.conv_transpose2d(torch.from_numpy(grads)[None], torch.from_numpy(motifs)[:, None],
                                stride=size, padding=size)[0, 0].numpy()
    np.testing.assert_allclose(parts[0] + parts[1], perlin, rtol=0, atol=1e-6)

    fig = plt.figure(figsize=(13, 5.4), dpi=100)
    grid = fig.add_gridspec(3, 7, width_ratios=[1, .18, .62, .18, 1, .2, 2.05], height_ratios=[1, .3, 1],
                            wspace=.05, hspace=.12, left=.01, right=.99, top=.9, bottom=.02)
    extent = (-.5, n - .5, -.5, n - .5)
    nodes_r, nodes_c = np.indices((n, n))
    labels = ("row", "column")
    for i, row in enumerate((0, 2)):
        ax = fig.add_subplot(grid[row, 0])
        ax.scatter(nodes_c, nodes_r, c=grads[i], cmap="RdBu_r", vmin=-1, vmax=1, s=260, edgecolors="k", linewidths=.5)
        ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal", xticks=[], yticks=[])
        ax.set_title(f"{labels[i].capitalize()} components", fontsize=12)
        ax_k = fig.add_subplot(grid[row, 2])
        ax_k.imshow(motifs[i], origin="lower", cmap="RdBu_r", vmin=-.3, vmax=.3)
        ax_k.set(xticks=[], yticks=[])
        ax_k.set_title(f"{labels[i].capitalize()} motif", fontsize=12)
        ax_t = fig.add_subplot(grid[row, 4])
        ax_t.imshow(parts[i], origin="lower", cmap="RdBu_r", vmin=-.6, vmax=.6, extent=extent)
        ax_t.set(xticks=[], yticks=[])
        ax_t.set_title(f"{labels[i].capitalize()} up-convolution", fontsize=12)
        for col, symbol in ((1, "⊛"), (3, "=")):
            ax_s = fig.add_subplot(grid[row, col])
            ax_s.text(.5, .5, symbol, ha="center", va="center", fontsize=24)
            ax_s.set_axis_off()
    ax_plus = fig.add_subplot(grid[1, 4])
    ax_plus.text(.5, .5, "+", ha="center", va="center", fontsize=30)
    ax_plus.set_axis_off()
    ax_eq = fig.add_subplot(grid[:, 5])
    ax_eq.text(.5, .5, "=", ha="center", va="center", fontsize=30)
    ax_eq.set_axis_off()
    ax_p = fig.add_subplot(grid[:, 6])
    ax_p.imshow(perlin, origin="lower", cmap="RdBu_r", vmin=-.6, vmax=.6, extent=extent)
    ax_p.quiver(nodes_c, nodes_r, grads[1], grads[0], angles="xy", scale_units="xy", scale=2.4,
                width=.008, color=".1")
    ax_p.set(xticks=[], yticks=[])
    ax_p.set_title("Perlin noise: one two-channel ConvTranspose2d", fontsize=12)
    fig.savefig("two_upconvs.png")
    plt.close(fig)


if __name__ == "__main__":
    upconv_animation()
    projector_figure()
    two_upconvs_figure()
