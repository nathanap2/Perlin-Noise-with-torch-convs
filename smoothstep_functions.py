def fade(t):
    """Cubic Hermite smoothstep (Perlin 1985): 3t^2 - 2t^3 on [0, 1]."""
    return 3.0 * t**2 - 2.0 * t**3

