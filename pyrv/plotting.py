"""Per-line diagnostic plots (data, total model, star components) in multi-page PDFs."""
from __future__ import annotations

import os

import numpy as np


def plot_fit(res, outdir, ncols=4, nrows=5, fmt="pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    m, p = res.model, res.p
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ld in m.lines:
        ln = m.ds.lines[ld.l]
        y = m.line_model(p, ld)
        profs = m.star_profiles(p, ld)
        cont = m.continuum(p, ld)
        path = os.path.join(outdir, "%s.%s" % (ln.name, fmt))
        per_page = ncols * nrows
        with PdfPages(path) as pdf:
            for start in range(0, len(ld.bounds), per_page):
                fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.2 * nrows), squeeze=False)
                for ax, (e, a, b) in zip(axes.ravel(), ld.bounds[start:start + per_page]):
                    w = ld.W[a:b]
                    ax.plot(w, ld.F[a:b], "k-", lw=0.7)
                    ax.plot(w, y[a:b], "r-", lw=1.0)
                    for s, pr in enumerate(profs):
                        c = cont[a:b] if np.ndim(cont) else cont
                        ax.plot(w, c - m.sign[ld.l, s] * pr[a:b], "-", color="C%d" % (s + 1), lw=0.8)
                    for c in (res.clipped or []):
                        if c["line"] == ln.name and c["epoch"] == m.labels[e]:
                            ax.plot(c["wave"], c["flux"], "rx", ms=5)
                    ax.axvline(ln.lam0, color="m", ls=":", lw=0.7)
                    if ln.yrange:
                        ax.set_ylim(*ln.yrange)
                    ax.set_title("%s / %s" % (m.labels[e], ln.name), fontsize=7)
                    ax.tick_params(labelsize=6)
                for ax in axes.ravel()[len(ld.bounds[start:start + per_page]):]:
                    ax.axis("off")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
        paths.append(path)
    return paths
