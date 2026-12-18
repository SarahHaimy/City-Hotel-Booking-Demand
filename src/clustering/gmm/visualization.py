"""From the project root run python -m src.clustering.gmm.visualization."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def make_report(X, X_pca, labels, pca, output="outputs/clustering/gmm"):
    """Use the fitted model's assignments. The first two PCs are for display only."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(labels)
    assert len(X) == len(X_pca) == len(labels)
    groups = X.assign(cluster=labels).groupby("cluster")
    summary = groups.size().to_frame("bookings")
    summary["share_pct"] = 100 * summary.bookings / len(X)
    for column in ["LeadTime", "TotalNights", "TotalGuests", "TotalOfSpecialRequests", "ADR"]:
        summary[column] = groups[column].mean()
    for column in ["HasChildren", "HasParking", "IsRepeatedGuest"]:
        summary[column + "_pct"] = 100 * groups[column].mean()
    summary["zero_ADR_pct"] = 100 * groups.ADR.apply(lambda x: x.eq(0).mean())
    summary = summary.sort_values("LeadTime")
    summary.round(4).to_csv(out / "cluster_profiles.csv")
    print(summary.T.round(2).to_string())
    assert len(summary) == 2, "This report is designed for the tuned two-cluster GMM."
    first, second = summary.index
    a, b = summary.loc[first], summary.loc[second]
    shares = pca.explained_variance_ratio_
    total = shares[:2].sum()
    colors = ["#b64716", "#006880"]
    ink, muted = "#142e43", "#465e70"

    fig = plt.figure(figsize=(13, 7.6), facecolor="white")
    def write(x, y, text, size=11, color=ink, bold=False, align="left"):
        fig.text(x, y, text, color=color, fontsize=size, ha=align,
                 weight="bold" if bold else "normal", va="center")

    write(.055, .94, "CITY HOTEL    /    GMM CLUSTERING", 10, colors[1], True)
    write(.95, .94, f"{len(X):,} bookings", 11, muted, True, "right")
    write(.055, .869, "Earlier bookings tend to have longer stays", 23, ink, True)
    write(.055, .808, f"The two groups overlap in this view. The first two components show {total:.2%} of the variance.", 12, muted)
    ax = fig.add_axes([.085, .215, .45, .525])
    ax.set_axisbelow(True)
    ax.grid(color="#e3ebef", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["bottom", "left"]:
        ax.spines[side].set_color("#bdcbd2")
    ax.tick_params(colors=muted, labelsize=9)
    ax.set_xlabel(f"Principal component 1  ({shares[0]:.2%})", color=ink, labelpad=9)
    ax.set_ylabel(f"Principal component 2  ({shares[1]:.2%})", color=ink, labelpad=9)
    # Shuffle only the drawing order so one cluster does not cover the other.
    order = np.random.default_rng(42).permutation(len(labels))
    hues = np.where(labels == first, colors[0], colors[1])
    ax.scatter(X_pca[order, 0], X_pca[order, 1], c=hues[order], s=5,
               alpha=.22, edgecolors="none", rasterized=True)
    write(.58, .734, "Booking profiles", 15, ink, True)
    for x, cid, color in zip([.815, .952], summary.index, colors):
        write(x, .677, f"Cluster {cid}", 11, color, True, "right")
    fields = [
        ("Bookings", "bookings", ",.0f"), ("Share", "share_pct", ".2f"),
        ("Days booked ahead", "LeadTime", ".1f"),
        ("Nights", "TotalNights", ".2f"), ("Guests (approx.)", "TotalGuests", ".2f"),
        ("With children", "HasChildren_pct", ".1f"),
        ("Repeat guests", "IsRepeatedGuest_pct", ".1f"),
        ("Daily rate", "ADR", ".2f")]
    for i, (name, key, fmt) in enumerate(fields):
        y = .625 - i * .052
        fig.add_artist(plt.Line2D([.58,.952],[y+.026]*2,transform=fig.transFigure,
                                  color="#dce5e9",linewidth=.8))
        write(.58,y,name,10.5,muted)
        for x, row, color in zip([.815,.952], [a,b],colors):
            value = format(row[key],fmt)
            if key.endswith("_pct"):
                value += "%"
            if key=="ADR":
                value="€"+value
            write(x,y,value,11,color,True,"right")
    write(.58, .202, "Days, nights, guests and daily rates are averages.", 9, muted)
    write(.055, .086, f"GMM used {X_pca.shape[1]} components ({shares.sum():.2%} of variance). Color shows the model’s assignment for each booking.", 10, ink)
    write(.055, .047, "Daily rate was examined after clustering. The guest count adds one when any babies are present.", 9.5, muted)
    fig.savefig(out / "gmm_segments.png", dpi=200)
    fig.savefig(out / "gmm_segments.pdf", dpi=180)
    plt.close(fig)

    # Identify groups by their profile, even when GMM swaps the numeric labels.
    text = f"""# Interpretation of the tuned Gaussian mixture model

The model grouped {len(X):,} bookings by lead time, length of stay, approximate party size, special requests, presence of children, parking requests and repeat-guest status. It used two spherical components and ten initializations.

**Cluster {first} — Shorter stays booked closer to arrival.** These {a.bookings:,.0f} bookings ({a.share_pct:.2f}%) were made {a.LeadTime:.1f} days before arrival on average. They averaged {a.TotalNights:.2f} nights and {a.TotalGuests:.2f} guests. Repeat guests accounted for {a.IsRepeatedGuest_pct:.1f}% of bookings, compared with {b.IsRepeatedGuest_pct:.1f}% in the other group.

**Cluster {second} — Longer stays booked further ahead.** These {b.bookings:,.0f} bookings ({b.share_pct:.2f}%) were made {b.LeadTime:.1f} days in advance on average. They averaged {b.TotalNights:.2f} nights and {b.TotalGuests:.2f} guests. Children or babies were present in {b.HasChildren_pct:.1f}% of bookings, compared with {a.HasChildren_pct:.1f}% in Cluster {first}.

The average daily rate was €{a.ADR:.2f} in Cluster {first} and €{b.ADR:.2f} in Cluster {second}. The model did not use price to assign bookings. This difference is descriptive and does not establish that booking earlier causes a higher rate.

The plot displays the first two principal components ({total:.2%} of the variance). GMM used all {X_pca.shape[1]} retained components ({shares.sum():.2%}). The groups overlap, so these profiles describe average tendencies. The records represent bookings and cannot establish individual travel motives. Party size counts the presence of babies as one additional guest.
"""
    (out / "interpretation.md").write_text(text, encoding="utf-8")
    print("Saved files in", out.resolve())


if __name__ == "__main__":
    # The existing tuned.py script fits the model when imported.
    from src.clustering.gmm.tuned import X, X_pca, labels, pca
    make_report(X, X_pca, labels, pca)
