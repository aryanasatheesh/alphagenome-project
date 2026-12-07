#!/usr/bin/env python3
"""Diagnostic 2, quantile version (Dec 7): what does normalisation change, and for which variants?

Before = raw ISM |s|.  After = matched quantile (each track's |s| ranked against
the 518 null SNPs in that track). Definitions: see diag_quantile_common.py
(fixed before these figures were made).

Figures (results/figures/diagnostics/):
  diag2qa_track_loudness.png   where effects grow or shrink. Quantile has no single
      multiplier per track: how loud a track is depends on which part of the null
      you look at. Shown for the middle (null median) and the tail (null 95th
      percentile, which decides "unusual" calls), relative to the median track.
      Where the two disagree, a track's null has a different shape, which is
      what one ratio per track cannot fix.
  diag2qb_before_after.png   every lead's brain size and brain-vs-body tilt, before
      vs after, with the null's 95th percentiles; null SNPs in grey for the noise
      of re-measuring; brain-specific leads (both criteria) ringed.
  diag2qc_mover_profiles.png  leads whose tilt moves most (up and down, among leads
      whose overall effect is at least typical), and leads whose brain-specific
      status changes or stays: per-tissue shape before vs after, and the actual
      quantile size per tissue against the null's 95th percentile and median.
Tables: diag2q_lead_changes.tsv (every lead), diag2q.log.txt

Usage (from the repo root)
  python3 phase2/plot_normalisation_changes_quantile.py
  Options: --norm-dir results/profiles/matched_quantile_shared_global --n-movers 3
           --outdir results/figures/diagnostics
Requires: numpy, matplotlib; diag_quantile_common.py and tissue_profiles.py in the same folder.
"""

import argparse
import csv
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_quantile_common as dq  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
CLS_COL = {"stays": BLUE, "lost": ORANGE, "gained": AQUA, "neither": "#555555"}


def gmean(v):
    return float(np.exp(np.log(v).mean()))


def quad(b, a):
    return np.where(b, np.where(a, "stays", "lost"), np.where(a, "gained", "neither"))


def main():
    ap = argparse.ArgumentParser(description="What quantile normalisation changes: tissues and variants.")
    ap.add_argument("--norm-dir", default="results/profiles/matched_quantile_shared_global")
    ap.add_argument("--n-movers", type=int, default=3, help="movers to show in each direction")
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    D = dq.load(args.norm_dir)
    M = dq.measures(D)
    keys, lead, tcat, cats, summ = D["keys"], D["lead"], D["tcat"], D["cats"], D["summ"]
    b, a = M["before"], M["after"]
    gene = {k: summ[k].get("nearest_gene", "") for k in keys}
    is_cns = tcat == "CNS"

    lines = [f"plot_normalisation_changes_quantile.py  {datetime.now().isoformat(timespec='seconds')}",
             f"Run: {args.norm_dir}; leads {int(lead.sum())}, null {int((~lead).sum())}; {len(D['tracks'])} tracks; "
             f"brain = CNS ({int(is_cns.sum())} tracks); body = {len(D['body_cats'])} categories, each counted once"]

    # ---------------- A. loudness of each track, middle vs tail of the null
    N = D["A"][~lead]
    mid, tail = np.median(N, 0), np.percentile(N, 95, 0)
    m_mid, m_tail = np.median(mid) / mid, np.median(tail) / tail          # >1: quiet track, effects grow
    r = float(np.corrcoef(np.log(m_mid), np.log(m_tail))[0, 1])
    shape = tail / mid
    lines += ["", "A. How much each tissue is scaled, relative to the median track (geometric mean over its tracks; "
              ">1 = quiet, so effects grow).",
              "   middle = from the null median; tail = from the null 95th percentile (what decides 'unusual')",
              f"   agreement between middle and tail across tracks: r = {r:.2f} (log scale); "
              f"tail/middle of the null per track ranges {shape.min():.1f}-{shape.max():.1f}x"]
    cm = {c: (gmean(m_mid[tcat == c]), gmean(m_tail[tcat == c])) for c in cats}
    for c in sorted(cats, key=lambda c: -cm[c][1]):
        lines.append(f"   {c:<28} middle {cm[c][0]:5.2f}   tail {cm[c][1]:5.2f}   (n {int((tcat == c).sum())})")
    bodyg = [np.exp(np.mean([np.log(cm[c][i]) for c in D["body_cats"]])) for i in (0, 1)]
    lines.append(f"   -> brain vs body: middle {cm['CNS'][0] / bodyg[0]:.2f}x, tail {cm['CNS'][1] / bodyg[1]:.2f}x")

    # ---------------- B. calls before and after
    lines += ["", "B. Brain size, tilt and calls (thresholds = the null's 95th percentile of the same measure):",
              f"   before (raw |s|): brain size > {b['brain_thr']:.4f}; tilt log2(brain/body) > {b['tilt_thr']:+.2f}",
              f"   after (quantile): brain size > {a['brain_thr']:.3f}; tilt brain - body > {a['tilt_thr']:+.3f}"]
    for tag, m in (("before", b), ("after", a)):
        lines.append(f"   {tag:<7} leads: unusually large in brain {int(m['brain_big'][lead].sum())}, brain-leaning "
                     f"{int(m['leaning'][lead].sum())}, brain-specific (both) {int(m['specific'][lead].sum())}  |  "
                     f"null rate: {100 * m['brain_big'][~lead].mean():.1f}%, {100 * m['leaning'][~lead].mean():.1f}%, "
                     f"{100 * m['specific'][~lead].mean():.1f}%")
    qs = {"brain size": quad(b["brain_big"], a["brain_big"]), "tilt": quad(b["leaning"], a["leaning"]),
          "brain-specific": quad(b["specific"], a["specific"])}
    lines.append("   crossings before -> after (stays / lost / gained), leads vs null SNPs (re-measuring noise):")
    for nm, s_ in qs.items():
        cl, cn = Counter(s_[lead]), Counter(s_[~lead])
        lines.append(f"     {nm:<15} leads {cl['stays']}/{cl['lost']}/{cl['gained']} of {int(lead.sum())}   "
                     f"null {cn['stays']}/{cn['lost']}/{cn['gained']} of {int((~lead).sum())}")

    delta = a["tilt_pct"] - b["tilt_pct"]                         # change in tilt, as percentile among the null
    lines.append(f"   change in tilt (percentile among null SNPs, after - before): null median {np.median(delta[~lead]):+.1f}, "
                 f"middle 90% {np.percentile(delta[~lead], 5):+.1f} to {np.percentile(delta[~lead], 95):+.1f}")
    li = np.where(lead)[0]
    typical = float(np.median(a["overall"][~lead]))
    big = li[a["overall"][li] >= typical]
    up = list(big[np.argsort(-delta[big])][:args.n_movers])
    down = list(big[np.argsort(delta[big])][:args.n_movers])

    # breadth: categories (>= 3 tracks) where the lead's mean quantile beats the null's 95th percentile
    pc = [c for c in cats if (tcat == c).sum() >= 3]
    Cq = dq.cat_means(D["Q"], tcat, pc)
    thr95, thr50 = np.percentile(Cq[~lead], 95, axis=0), np.percentile(Cq[~lead], 50, axis=0)
    above = Cq > thr95
    lines.append(f"   breadth (tissues above the null's 95th, of {len(pc)}): null SNPs with >=1: "
                 f"{100 * np.mean(above[~lead].sum(1) >= 1):.0f}%, >=3: {100 * np.mean(above[~lead].sum(1) >= 3):.0f}%")

    rows = []
    for i in li:
        rows.append({"rsid": keys[i][1], "nearest_gene": gene[keys[i]],
                     "brain_before_raw": b["brain"][i], "brain_before_null_pct": b["brain_pct"][i],
                     "brain_after_q": a["brain"][i], "brain_after_null_pct": a["brain_pct"][i],
                     "tilt_before_log2": b["tilt"][i], "tilt_before_null_pct": b["tilt_pct"][i],
                     "tilt_after_q": a["tilt"][i], "tilt_after_null_pct": a["tilt_pct"][i],
                     "tilt_pct_change": delta[i],
                     "leaning_before": bool(b["leaning"][i]), "leaning_after": bool(a["leaning"][i]),
                     "brain_big_before": bool(b["brain_big"][i]), "brain_big_after": bool(a["brain_big"][i]),
                     "specific_before": bool(b["specific"][i]), "specific_after": bool(a["specific"][i]),
                     "specific_status": M["status"][i], "overall_mean_q": a["overall"][i],
                     "tissues_above_null95": int(above[i].sum()), "of_tissues": len(pc),
                     "which_tissues": ",".join(pc[j] for j in np.where(above[i])[0])})
    rows.sort(key=lambda r: -abs(r["tilt_pct_change"]))
    with open(out / "diag2q_lead_changes.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r_ in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r_.items()})

    def desc(i):
        return (f"{keys[i][1]:<14}{gene[keys[i]][:14]:<15} tilt pct {b['tilt_pct'][i]:3.0f} -> {a['tilt_pct'][i]:3.0f}; "
                f"brain pct {b['brain_pct'][i]:3.0f} -> {a['brain_pct'][i]:3.0f}; overall q {a['overall'][i]:.2f}; "
                f"above null in {int(above[i].sum())}/{len(pc)} tissues")
    lines.append(f"   movers: among leads with overall mean quantile >= the null median ({typical:.2f}): {len(big)} leads")
    lines.append("   tilt rose most:")
    lines += ["     " + desc(i) for i in up]
    lines.append("   tilt fell most:")
    lines += ["     " + desc(i) for i in down]
    lines.append("   brain-specific before or after:")
    spec_any = [i for i in li if b["specific"][i] or a["specific"][i]]
    lines += [f"     {M['status'][i]:<16}" + desc(i) for i in spec_any]
    lines.append("   brain-leaning (tilt) after, with brain size percentile after:")
    lines += [f"     {keys[i][1]:<14}{gene[keys[i]][:14]:<15} brain pct {a['brain_pct'][i]:3.0f}; tilt pct "
              f"{a['tilt_pct'][i]:3.0f}" for i in sorted([i for i in li if a["leaning"][i]], key=lambda i: -a["tilt"][i])]
    lines.append("   tilt crossers (leads):")
    lines += [f"     {qs['tilt'][i]:<8}" + desc(i) for i in li if qs["tilt"][i] in ("lost", "gained")]

    # ---------------- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})
    ticks = [0.5, 0.75, 1, 1.5, 2, 3]

    # A
    order = sorted(cats, key=lambda c: cm[c][1])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 0.3 * len(order) + 2.2), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, c in enumerate(order):
        col = BLUE if c == "CNS" else INK
        ax.plot([cm[c][0], cm[c][1]], [i, i], color="#bbbbbb", lw=1.5, zorder=1)
        ax.scatter([cm[c][0]], [i], s=38, facecolor="white", edgecolor=col, lw=1.4, zorder=3)
        ax.scatter([cm[c][1]], [i], s=38, color=col, zorder=3)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(order)), [f"{c.replace('_', ' ')} ({int((tcat == c).sum())})" for c in order], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("scaling relative to the median track (log; >1 = quiet track, effects grow)")
    ax.set_title("Per tissue (average of its tracks)\nopen = middle of the null (median); filled = tail (95th pct)",
                 loc="left", fontsize=9.5)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="middle (typical variant)"),
                       Line2D([], [], marker="o", ls="", color=INK, label="tail (decides 'unusual')"),
                       Line2D([], [], marker="o", ls="", color=BLUE, label="brain (CNS)")],
              frameon=False, fontsize=7.5, loc="lower right")
    ax2.scatter(m_mid[~is_cns], m_tail[~is_cns], s=12, color="#9a9a9a", lw=0, label="other tracks")
    ax2.scatter(m_mid[is_cns], m_tail[is_cns], s=20, color=BLUE, lw=0, label="brain (CNS) tracks")
    lo_, hi_ = min(m_mid.min(), m_tail.min()) * 0.9, max(m_mid.max(), m_tail.max()) * 1.1
    ax2.plot([lo_, hi_], [lo_, hi_], color=MUTED, ls=":", lw=0.9)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(ticks, [str(t) for t in ticks])
    ax2.set_yticks(ticks, [str(t) for t in ticks])
    for a_ in (ax2.xaxis, ax2.yaxis):
        a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlim(lo_, hi_)
    ax2.set_ylim(lo_, hi_)
    ax2.set_xlabel("scaling from the middle of the null")
    ax2.set_ylabel("scaling from the tail of the null")
    ax2.set_title(f"Per track: middle vs tail (r = {r:.2f}); dotted = they agree\noff the line = that track's null has "
                  "a different shape\n(one ratio per track can't correct a shape difference)", loc="left", fontsize=9.5)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Where quantile normalisation makes effects grow or shrink: it depends on which part of the "
                 "distribution you look at", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "diag2qa_track_loudness.png", dpi=180)
    plt.close(fig)

    # B
    spec_ring = [i for i in li if a["specific"][i] or b["specific"][i]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8))
    panels = (("brain size", np.log10(b["brain"]), a["brain"], np.log10(b["brain_thr"]), a["brain_thr"],
               "brain size BEFORE: raw mean |s| over brain tracks (log10)",
               "brain size AFTER: mean quantile over brain tracks"),
              ("tilt", b["tilt"], a["tilt"], b["tilt_thr"], a["tilt_thr"],
               "tilt BEFORE: log2(brain / body), raw |s|", "tilt AFTER: brain - body, mean quantile"))
    for ax, (nm, x, y, tx, ty, xl, yl) in zip(axes, panels):
        cls = qs[nm]
        ax.scatter(x[~lead], y[~lead], s=9, color="#c4c4c4", lw=0, zorder=1,
                   label=f"null SNPs ({int((~lead).sum())}); crossing: "
                         f"{Counter(cls[~lead])['lost']} lost, {Counter(cls[~lead])['gained']} gained")
        names = {"stays": "above the null before and after", "lost": "above only before",
                 "gained": "above only after", "neither": "neither"}
        for c in ("neither", "stays", "lost", "gained"):
            m = lead & (cls == c)
            ax.scatter(x[m], y[m], s=26 if c != "neither" else 13, color=CLS_COL[c], lw=0, zorder=3,
                       label=f"leads: {names[c]} ({int(m.sum())})")
        ax.scatter(x[spec_ring], y[spec_ring], s=120, facecolor="none", edgecolor=INK, lw=1.1, zorder=4,
                   label="brain-specific (size and tilt) before or after")
        ax.axvline(tx, color=MUTED, lw=0.9)
        ax.axhline(ty, color=MUTED, lw=0.9)
        lab = set(spec_ring)                       # size panel: only the ringed leads (crossers are in the table)
        if nm == "tilt":
            lab |= {i for i in li if cls[i] in ("lost", "gained")} | set(up) | set(down)
        for i in lab:
            off = (4, -9) if i in down else (4, 3)
            ax.annotate(keys[i][1], (x[i], y[i]), fontsize=6.5, xytext=off, textcoords="offset points", color=INK)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{nm.capitalize()}: before vs after\nlines = the null's 95th percentile (before: vertical; "
                     "after: horizontal)", loc="left", fontsize=9.5)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("How quantile normalisation moves each lead's brain size and brain-vs-body tilt "
                 "(brain-specific = above the null on both, after)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "diag2qb_before_after.png", dpi=180)
    plt.close(fig)

    # C
    picks = [(i, "tilt rose most") for i in up] + [(i, "tilt fell most") for i in down]
    seen = {i for i, _ in picks}
    for i in spec_any:
        if i not in seen:
            picks.append((i, {"stays": "brain-specific before and after", "normalised_away": "brain-specific only before",
                              "grew": "brain-specific only after"}[M["status"][i]]))
            seen.add(i)
    pm = [tcat == c for c in pc]
    x_ = np.arange(len(pc))
    labels = [c.replace("_", " ")[:12] for c in pc]
    fig, axes = plt.subplots(len(picks), 2, figsize=(12, 2.5 * len(picks) + 1.2), squeeze=False)
    for row, (i, tag) in enumerate(picks):
        col = ORANGE if ("fell" in tag or "only before" in tag) else AQUA
        ax = axes[row, 0]
        before = np.array([D["A"][i, m].mean() for m in pm])
        after = Cq[i]
        ax.bar(x_ - 0.2, before / before.mean(), 0.4, color="#9a9a9a", label="before (raw |s|)")
        ax.bar(x_ + 0.2, after / after.mean(), 0.4, color=col, label="after (quantile)")
        ax.set_ylabel("relative size\n(mean = 1)", fontsize=7)
        ax.set_title(f"{keys[i][1]} {gene[keys[i]][:14]}: {tag}\ntilt percentile among null SNPs "
                     f"{b['tilt_pct'][i]:.0f} -> {a['tilt_pct'][i]:.0f}; brain size percentile "
                     f"{b['brain_pct'][i]:.0f} -> {a['brain_pct'][i]:.0f}", loc="left", fontsize=8)
        ax = axes[row, 1]
        hit = after > thr95
        ax.bar(x_, after, 0.6, color=np.where(hit, col, "#cfcfcf"), zorder=2)
        ax.hlines(thr95, x_ - 0.38, x_ + 0.38, color=INK, lw=1.6, zorder=3)
        ax.hlines(thr50, x_ - 0.3, x_ + 0.3, color=MUTED, lw=1.0, ls=(0, (2, 1.5)), zorder=3)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("mean quantile over\nthe tissue's tracks", fontsize=7)
        nm_ = [pc[j].replace("_", " ") for j in np.where(hit)[0]]
        names = (", ".join(nm_[:5]) + (f" + {len(nm_) - 5} more" if len(nm_) > 5 else "")) or "none"
        ax.set_title(f"actual size after normalisation vs the null: above in {int(hit.sum())}/{len(pc)}\n({names})",
                     loc="left", fontsize=8)
        for a_ in axes[row]:
            a_.axvspan(-0.5, 0.5, color=BLUE, alpha=0.08)
            a_.set_xticks(x_, labels if row == len(picks) - 1 else [""] * len(x_), rotation=60, ha="right", fontsize=6.5)
            a_.set_xlim(-0.6, len(pc) - 0.4)
            a_.grid(axis="x", visible=False)
    fig.legend(handles=[Patch(color="#9a9a9a", label="left: before (raw |s|)"),
                        Patch(color=AQUA, label="after: tilt rose / brain-specific after"),
                        Patch(color=ORANGE, label="after: tilt fell / brain-specific only before"),
                        Patch(color="#cfcfcf", label="right: not above the null's 95th percentile"),
                        Line2D([], [], color=INK, lw=1.6, label="right: null SNPs' 95th percentile"),
                        Line2D([], [], color=MUTED, lw=1.0, ls=(0, (2, 1.5)), label="right: null SNPs' median")],
               frameon=False, fontsize=7.5, ncol=3, loc="upper left",
               bbox_to_anchor=(0.01, 1 - 0.9 / fig.get_figheight()))
    fig.suptitle("Leads whose tilt moves most, and leads that are brain-specific before or after (brain shaded)\n"
                 "left: per-tissue profile before vs after, each scaled to mean 1 (shape only)\n"
                 "right: the lead's quantile size in each tissue vs the 518 null SNPs (quantile: 0.5 = a typical "
                 "ordinary variant, 1 = larger than all of them)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.35 / fig.get_figheight()))
    fig.savefig(out / "diag2qc_mover_profiles.png", dpi=180)
    plt.close(fig)

    lines += ["", f"Written to {out}/: diag2qa_track_loudness.png, diag2qb_before_after.png, "
              "diag2qc_mover_profiles.png, diag2q_lead_changes.tsv"]
    (out / "diag2q.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
