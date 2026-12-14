"""Translation-invariant shape measurements for periodic two-dimensional worlds."""


def shape_signals(x, xp):
    """Measure a batch of nonnegative mass images [N, H, W] using NumPy or JAX.

    Each axis is a circle. Its variance is the mean squared chord distance
    from the circular moment, in pixel units. No choice of seam or centroid
    direction is needed, even for a band that spans the entire world.
    """
    _, height, width = x.shape

    def basis(size):
        phase = xp.arange(size) * (2 * xp.pi / size)
        return xp.stack((xp.cos(phase), xp.sin(phase)), axis=-1)

    rows, cols = basis(height), basis(width)
    mass = x.sum(axis=(1, 2))
    scale = xp.maximum(mass**2, 1e-12)
    my = x.sum(axis=2) @ rows
    mx = x.sum(axis=1) @ cols
    ry, rx = height / (2 * xp.pi), width / (2 * xp.pi)
    vy = xp.maximum(1 - (my**2).sum(axis=1) / scale, 0) * ry**2
    vx = xp.maximum(1 - (mx**2).sum(axis=1) / scale, 0) * rx**2
    trace = xp.maximum(vx + vy, 1e-5)

    # A small, uniform disk has effective area approximately 2π times
    # its squared radius of gyration. Use the range from experiment 021.
    area = mass**2 / xp.maximum((x * x).sum(axis=(1, 2)), 1e-12)
    compactness = xp.clip(area / (2 * xp.pi * trace), 0, 1.05)

    # A translation rotates the two circular bases independently. Use the
    # larger absolute covariance of the two phase combinations (x+y, x-y)
    # to capture both diagonals without privileging a direction or origin.
    mixed = (rows.T @ (x @ cols)) * mass[:, None, None] - my[:, :, None] * mx[:, None, :]
    cc, cs = mixed[:, 0, 0], mixed[:, 0, 1]
    sc, ss = mixed[:, 1, 0], mixed[:, 1, 1]
    cross_sq = xp.maximum((cc + ss)**2 + (cs - sc)**2, (cc - ss)**2 + (cs + sc)**2) * (rx * ry / scale)**2
    # (λ_max - λ_min) / (λ_max + λ_min) for the two-axis covariance.
    contrast = xp.sqrt((vx - vy)**2 + 4 * cross_sq) / trace
    anisotropy = xp.where(area > 1 + 1e-5, xp.minimum(contrast, 1), 0.)
    return {'compactness': compactness, 'anisotropy': anisotropy}
