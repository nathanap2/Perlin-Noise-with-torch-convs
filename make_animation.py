"""Build a Perlin cell from its four corners, then reveal the surrounding field."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

from manage_kernel import build_perlin_transpose_conv


@torch.inference_mode()
def main():
    size = 32
    layer = build_perlin_transpose_conv(size)
    rows, cols = np.indices((7, 7))
    angles = np.random.default_rng(21).uniform(0, 2 * np.pi, rows.shape)
    corners = [(2, 2), (2, 3), (3, 3), (3, 2)]
    for site, degrees in zip(corners, (35, 145, 45, 320)):
        angles[site] = np.deg2rad(degrees)
    gradients = torch.tensor(np.stack((np.sin(angles), np.cos(angles))), dtype=torch.float32)
    strengths = np.zeros_like(angles, dtype=np.float32)
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=96)
    fig.subplots_adjust(left=.04, right=.96, bottom=.09, top=.90)
    fig.text(.5, .04, "Blue = negative     White = zero     Red = positive", ha="center", fontsize=10)
    frames, durations = [], []

    def frame(title, zoom, hold):
        vectors = gradients * torch.from_numpy(strengths)
        field = layer(vectors[None])[0, 0].numpy()
        ax.clear()
        edge = .5 / size
        ax.imshow(field, origin="lower", extent=(-edge, 6+edge, -edge, 6+edge),
                  cmap="RdBu_r", vmin=-.6, vmax=.6, interpolation="bilinear")
        for k in range(7):
            ax.axhline(k, color=".35", lw=.5, alpha=.28)
            ax.axvline(k, color=".35", lw=.5, alpha=.28)
        ax.add_patch(Rectangle((2, 2), 1, 1, fill=False, edgecolor=".12", lw=1.8))
        active = strengths > 0
        ax.quiver(cols[active], rows[active], vectors[1].numpy()[active], vectors[0].numpy()[active],
                  angles="xy", scale_units="xy", scale=3, units="xy", width=.018, color=".12")
        origin = 1.25 * (1 - zoom)
        end = 3.75 + 2.25 * zoom
        ax.set(xlim=(origin, end), ylim=(origin, end))
        ax.set_axis_off()
        ax.set_title(title, fontsize=14)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
        durations.append(hold)
        return field[2*size:3*size+1, 2*size:3*size+1].copy()

    titles = ["One gradient draws two lobes", "The second gradient reinforces the red",
              "The third gradient cancels some red", "Four gradients complete the cell"]
    for site, title in zip(corners, titles):
        for strength in np.linspace(.125, 1, 8):
            strengths[site] = strength
            completed_cell = frame(title, 0, 900 if strength == 1 else 95)

    for zoom in np.linspace(0, 1, 12):
        frame("The four motifs in a larger grid", zoom, 400 if zoom == 1 else 85)
    neighbors = strengths == 0
    for strength in np.linspace(.1, 1, 10):
        strengths[neighbors] = strength
        cell = frame("Neighbors fill the surrounding cells", 1, 2200 if strength == 1 else 120)
        np.testing.assert_array_equal(cell, completed_cell)

    frames[0].save("four_corners.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
