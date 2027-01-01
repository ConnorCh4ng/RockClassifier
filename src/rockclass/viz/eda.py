import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def class_grid(df, raw_dir, cls, n=16, seed=0):
    sub = df[df["genetic"] == cls]
    sub = sub.sample(min(n, len(sub)), random_state=seed)
    fig, axes = plt.subplots(4, 4, figsize=(10, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, sub.iterrows()):
        im = Image.open(raw_dir / r["relpath"])
        im.thumbnail((400, 400))
        ax.imshow(im)
        ax.set_title(f"{r['section_id']} {r.get('modality', '')}", fontsize=7)
    fig.suptitle(cls)
    return fig


def plot_pk_by_class(d, kc, pk_cols, class_col="genetic", group_col="section_id", ax=None):
    ax = ax or plt.gca()
    sec = d.groupby([class_col, group_col])[pk_cols].mean()
    for cls, g in sec.groupby(level=0):
        lo, med, hi = np.percentile(g.to_numpy(), [16, 50, 84], axis=0)
        ax.plot(kc, med, label=str(cls))
        ax.fill_between(kc, lo, hi, alpha=0.2)
    ax.set_xscale("log")
    ax.set_xlabel("k [cycles/pixel]")
    ax.set_ylabel("log normalized P(k)")
    ax.legend()
    return ax