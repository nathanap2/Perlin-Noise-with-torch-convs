from matplotlib import pyplot as plt
import numpy as np


def visualize_vector_field_quiver(field: np.ndarray):
    """Plot a (2, H, W) vector field where channel 0 is row (vertical) and channel 1 is col (horizontal)."""
    _, h, w = field.shape
    row_coords, col_coords = np.mgrid[0:h, 0:w]
    v_row, u_col = field
    plt.figure()
    plt.quiver(col_coords, row_coords, u_col, v_row, scale_units="xy", color="blue")
    plt.gca().set_aspect("equal")
    plt.show()
