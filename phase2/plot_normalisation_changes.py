#!/usr/bin/env python3
"""Diagnostic 2 (Choo, Dec 4): what does normalisation change, and for which variants?

Choo's questions: which variants get "normalised away", are there places where
the effect grows after normalisation, which variants change most, and are the
ones that change broadly active?

Normalisation here = the matched ratio: z = s / R(bin, track), R = P(track) x F
(global factor). Within a variant, every track is multiplied by 1/R, so
normalisation re-weights tracks: quiet tracks (small R) are scaled up, loud
tracks scaled down. Nothing is re-ordered within a track.

Brain-vs-body balance (scale-free, so a variant that is large everywhere can't
look brain-leaning just because it is large):
    balance = log2( mean |value| over CNS tracks / mean |value| over body tracks )
    0 = same in brain as in body; +1 = twice as large in brain
computed on raw |s| (before) and on |z| (after), for leads and null SNPs (null
values are leave-one-out normalised, from matched_profiles.py).
"Brain-leaning" = balance above the NULL's 95th percentile, separately before
and after, so each is judged against ordinary variants processed the same way.

Figures (results/figures/diagnostics/):
  diag2a_tissue_multipliers.png  how much normalisation scales each tissue up or
      down (1/R per track, relative to the median track): where effects grow
  diag2b_balance_before_after.png  every lead's balance before vs after, null SNPs
      in grey, the null's 95th percentiles as lines; quadrants = stays
      brain-leaning / normalised away / newly brain-leaning (grew) / neither;
      the largest movers labelled
  diag2c_mover_profiles.png  for the leads that move most (and whose effects are
      not tiny), the per-tissue profile before and after: are they broad?
Tables: diag2_lead_changes.tsv (every lead), diag2.log.txt

Movers are labelled only among leads whose overall effect (mean |z| over all
tracks) is at least the null median: for near-zero effects the balance is
mostly noise.

Usage (from the repo root)
  python3 phase2/plot_normalisation_changes.py
  Options: --norm-dir results/profiles/matched_ratio_shared_global --n-movers 4
           --outdir results/figures/diagnostics
Requires: numpy, matplotlib; tissue_profiles.py in the same folder.
"""

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tissue_profiles as tp  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"


def one(folder, suffix):
    f = sorted(Path(folder).glob(f"*{suffix}"))
    if not f:
        sys.exit(f"No *{suffix} in {folder}: run matched_profiles.py --mode matched --transform ratio first")
    return f[0]


def main():
    ap = argparse.ArgumentParser(description="What normalisation changes: tissues and variants.")
    ap.add_argument("--norm-dir", default="results/profiles/matched_ratio_shared_global")
    ap.add_argument("--n-movers", type=int, default=4, help="movers to show in each direction")
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    summ = {(r["set"], r["rsid"]): r for r in tp.read_tsv(one(args.norm_dir, "_snp_summary.tsv"))}
    zabs, sabs, ruler, cat_of = defaultdict(dict), defaultdict(dict), {}, {}
    for r in tp.read_tsv(one(args.norm_dir, "_track_values.tsv")):
        k, t = (r["set"], r["rsid"]), int(r["track_index"])
        zabs[k][t] = float(r["size"])
        sabs[k][t] = float(r["abs_score"])
        if r["set"] != "null":
            ruler[t] = float(r["ruler"])
        cat_of[t] = r["tissue_category"]
    tracks = sorted(cat_of)
    cats = sorted(set(cat_of.values()), key=lambda c: (c not in tp.NEURAL_CATS,
                  tp.NEURAL_CATS.index(c) if c in tp.NEURAL_CATS else 0, c))
    tcat = np.array([cat_of[t] for t in tracks])
    is_cns = tcat == "CNS"
    is_body = np.array([c not in tp.NOT_BODY for c in tcat])
    keys = sorted(zabs)
    lead = np.array([k[0] != "null" for k in keys])
    S = np.array([[sabs[k][t] for t in tracks] for k in keys])
    Z = np.array([[zabs[k][t] for t in tracks] for k in keys])

    def balance(M):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log2(M[:, is_cns].mean(1) / M[:, is_body].mean(1))
    b0, b1 = balance(S), balance(Z)
    ok = np.isfinite(b0) & np.isfinite(b1)
    size = Z.mean(1)
    n95_0, n95_1 = np.percentile(b0[~lead & ok], 95), np.percentile(b1[~lead & ok], 95)
    null_med_size = float(np.median(size[~lead]))
    null_shift = b1[~lead & ok] - b0[~lead & ok]

    # ---------------- A. tissue multipliers
    R = np.array([ruler[t] for t in tracks])
    mult = np.median(R) / R                     # >1: scaled up relative to the median track
    lines = [f"plot_normalisation_changes.py  {datetime.now().isoformat(timespec='seconds')}",
             f"Run: {args.norm_dir}; leads {int(lead.sum())}, null {int((~lead).sum())}; "
             f"{int(is_cns.sum())} CNS and {int(is_body.sum())} body tracks", "",
             "A. How much normalisation scales each tissue, relative to the median track "
             "(geometric mean over its tracks; >1 = scaled up):"]
    catmult = {c: float(np.exp(np.log(mult[tcat == c]).mean())) for c in cats}
    for c in sorted(cats, key=lambda c: -catmult[c]):
        v = mult[tcat == c]
        lines.append(f"  {c:<28}{catmult[c]:6.2f}   tracks {v.min():.2f}-{v.max():.2f}  (n {len(v)})")
    body_gm = float(np.exp(np.log(mult[is_body]).mean()))
    lines.append(f"  -> CNS vs body: CNS scaled {catmult['CNS'] / body_gm:.2f}x relative to body on average")

    # ---------------- B. balance before / after
    cls = np.where(b0 >= n95_0, np.where(b1 >= n95_1, "stays", "normalised_away"),
                   np.where(b1 >= n95_1, "grew", "neither"))
    delta = b1 - b0
    lines += ["", "B. Brain-vs-body balance, log2(CNS mean / body mean), before (raw |s|) and after (|z|):",
              f"  null 95th percentile: before {n95_0:+.2f}, after {n95_1:+.2f}",
              f"  shift from normalisation (after - before): null median {np.median(null_shift):+.2f} "
              f"(middle 90% {np.percentile(null_shift, 5):+.2f} to {np.percentile(null_shift, 95):+.2f}); "
              f"leads median {np.median(delta[lead & ok]):+.2f}",
              "  leads by quadrant (judged against the null before and after): " + ", ".join(
                  f"{c} {int(np.sum((cls == c) & lead))}" for c in ("stays", "normalised_away", "grew", "neither"))]
    li = np.where(lead & ok)[0]
    big = li[size[li] >= null_med_size]
    up = big[np.argsort(-delta[big])][:args.n_movers]
    down = big[np.argsort(delta[big])][:args.n_movers]

    def breadth(i):
        # tissue categories (>= 3 tracks) where this variant's mean |z| beats 95% of null SNPs
        n = 0
        tot = 0
        for c in cats:
            m = tcat == c
            if m.sum() < 3:
                continue
            tot += 1
            nullc = Z[~lead][:, m].mean(1)
            n += Z[i, m].mean() > np.percentile(nullc, 95)
        return n, tot

    rows = []
    for i in li:
        k = keys[i]
        n, tot = breadth(i)
        rows.append({"rsid": k[1], "nearest_gene": summ[k]["nearest_gene"], "balance_before": b0[i],
                     "balance_after": b1[i], "change": delta[i], "status": cls[i],
                     "overall_mean_abs_z": size[i], "categories_above_null95": n, "of_categories": tot})
    rows.sort(key=lambda r: -abs(r["change"]))
    with open(out / "diag2_lead_changes.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    byid = {r["rsid"]: r for r in rows}
    lines.append(f"  movers are labelled among leads with overall mean |z| >= null median ({null_med_size:.2f}): "
                 f"{len(big)} leads")
    for title, idx in (("largest increase (grew most)", up), ("smallest change (least affected)", down)):
        lines.append(f"  {title}:")
        for i in idx:
            r = byid[keys[i][1]]
            lines.append(f"    {r['rsid']:<14}{r['nearest_gene'][:16]:<17} before {r['balance_before']:+.2f} -> after "
                         f"{r['balance_after']:+.2f} ({r['change']:+.2f}); {r['status']}; overall |z| "
                         f"{r['overall_mean_abs_z']:.2f}; above null in {r['categories_above_null95']}/"
                         f"{r['of_categories']} tissues")
    lines.append("  quadrant changes (any size):")
    for c in ("normalised_away", "grew"):
        ids = [byid[keys[i][1]] for i in li if cls[i] == c]
        for r in sorted(ids, key=lambda r: r["change"]):
            lines.append(f"    {c:<16}{r['rsid']:<14}{r['nearest_gene'][:16]:<17}{r['balance_before']:+.2f} -> "
                         f"{r['balance_after']:+.2f}; overall |z| {r['overall_mean_abs_z']:.2f}; above null in "
                         f"{r['categories_above_null95']}/{r['of_categories']} tissues")

    # ---------------- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})

    # A
    order = sorted(cats, key=lambda c: catmult[c])
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(order) + 1.6))
    rng = np.random.default_rng(1)
    for i, c in enumerate(order):
        v = mult[tcat == c]
        col = BLUE if c == "CNS" else "#9a9a9a"
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=12, color=col, alpha=0.8, lw=0)
        ax.plot([catmult[c]] * 2, [i - 0.32, i + 0.32], color=INK, lw=2)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.75, 1, 1.5, 2], ["0.5", "0.75", "1", "1.5", "2"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(order)), [f"{c.replace('_', ' ')} ({int((tcat == c).sum())})" for c in order], fontsize=8)
    ax.set_xlabel("multiplier applied by normalisation, relative to the median track (log scale)")
    ax.set_title("Where normalisation makes effects grow (right) or shrink (left)\n"
                 "dot = track, bar = tissue average; brain (CNS) in blue", loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "diag2a_tissue_multipliers.png", dpi=180)
    plt.close(fig)

    # B
    fig, ax = plt.subplots(figsize=(7.8, 7))
    nl = ~lead & ok
    ax.scatter(b0[nl], b1[nl], s=10, color="#bbbbbb", lw=0, label=f"null SNPs ({int(nl.sum())})", zorder=1)
    colmap = {"stays": BLUE, "normalised_away": ORANGE, "grew": AQUA, "neither": "#555555"}
    labs = {"stays": "brain-leaning before and after", "normalised_away": "brain-leaning only before",
            "grew": "brain-leaning only after", "neither": "neither"}
    for c in ("neither", "stays", "normalised_away", "grew"):
        m = lead & ok & (cls == c)
        ax.scatter(b0[m], b1[m], s=24 if c != "neither" else 14, color=colmap[c], lw=0,
                   label=f"leads: {labs[c]} ({int(m.sum())})", zorder=3)
    lo = np.nanmin([b0[ok].min(), b1[ok].min()]) - 0.2
    hi = np.nanmax([b0[ok].max(), b1[ok].max()]) + 0.2
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=":")
    ax.axvline(n95_0, color=MUTED, lw=0.9)
    ax.axhline(n95_1, color=MUTED, lw=0.9)
    # for i in list(up) + [j for j in li if cls[j] in ("normalised_away", "grew")]:
    #     ax.annotate(f"{keys[i][1]} {summ[keys[i]]['nearest_gene'][:10]}", (b0[i], b1[i]), fontsize=7,
    #                 xytext=(5, 4), textcoords="offset points", color=INK)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("brain-vs-body balance BEFORE (log2 CNS / body, raw |s|)")
    ax.set_ylabel("brain-vs-body balance AFTER (log2 CNS / body, |z|)")
    ax.set_title("How normalisation moves each variant's brain-vs-body balance\n"
                 "lines: the null's 95th percentile before (vertical) and after (horizontal); dotted: no change",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "diag2b_balance_before_after.png", dpi=180)
    plt.close(fig)

    # C
    crossers = [i for i in li if cls[i] in ("normalised_away", "grew") and i not in set(up)]
    movers = [(i, "grew most") for i in up] + [(i, cls[i].replace("_", " ") + " (crossed the null line)")
                                               for i in crossers]
    if movers:
        ncol = 2
        nrow = int(np.ceil(len(movers) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.4 * nrow + 0.8), squeeze=False)
        pc = [c for c in cats if (tcat == c).sum() >= 3]
        for ax, (i, tag) in zip(axes.ravel(), movers):
            before = np.array([S[i, tcat == c].mean() for c in pc])
            after = np.array([Z[i, tcat == c].mean() for c in pc])
            before, after = before / before.mean(), after / after.mean()     # shape only: each scaled to mean 1
            x = np.arange(len(pc))
            ax.bar(x - 0.2, before, 0.4, color="#9a9a9a", label="before (raw)")
            ax.bar(x + 0.2, after, 0.4, color=ORANGE if "away" in tag else AQUA, label="after (normalised)")
            ax.axvspan(-0.5, 0.5, color=BLUE, alpha=0.08)
            r = byid[keys[i][1]]
            ax.set_title(f"{keys[i][1]} {r['nearest_gene'][:14]}: {tag}\nbalance change {r['change']:+.2f}; "
                         f"above the null in {r['categories_above_null95']}/{r['of_categories']} tissues",
                         loc="left", fontsize=8)
            ax.set_xticks(x, [c.replace("_", " ")[:12] for c in pc], rotation=60, ha="right", fontsize=6)
            ax.set_ylabel("relative size\n(mean = 1)", fontsize=7)
            ax.grid(axis="x", visible=False)
        for ax in axes.ravel()[len(movers):]:
            ax.axis("off")
        axes[0, 0].legend(frameon=False, fontsize=7)
        fig.suptitle("Leads that move most, and leads that cross the null's line: per-tissue profile before vs after\n"
                     "(brain shaded; each profile scaled to mean 1, so only its shape is compared)",
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "diag2c_mover_profiles.png", dpi=180)
        plt.close(fig)

    lines += ["", f"Written to {out}/: diag2a_tissue_multipliers.png, diag2b_balance_before_after.png, "
              "diag2c_mover_profiles.png, diag2_lead_changes.tsv"]
    (out / "diag2.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
