#!/usr/bin/env python3
"""Step 4b sanity check (Choo, Dec 4): what does the model actually predict around each variant?

For each variant in sanity_common.VARIANTS, runs AlphaGenome on the reference
and alternate sequence (same code as run_ism_pilot.py: same sequence fetch,
allele assignment, weights, window and score) and plots predicted DNase signal
for four tracks chosen from the variant's own scores:
  brain largest effect, brain median effect, body largest effect, body median effect.
Per track (one column each), three rows:
  1. +-10 kb: predicted signal with the risk and non-risk allele (is the variant
     in or near an open-chromatin peak? other peaks nearby?)
  2. +-2 kb zoom, the 501 bp scoring window shaded
  3. +-2 kb difference, risk minus non-risk (is the change local to the variant,
     or spread out / noisy?)
What a sensible result looks like: a peak at or near the variant whose height
changes inside the window, with little change far away.

It also checks reproducibility: every DNase track's risk-oriented score from this
run is compared with the stored score in results/ism (same weights should give
the same numbers to about 1e-4 or better; MPS vs CPU can differ slightly).

Usage (from the repo root, on the machine with the weights; about 15 s per variant)
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 phase2/plot_sanity_signal.py
  Options: --weights ~/alphagenome-weights/model_all_folds.safetensors
           --flank 2000 --context 10000 --bin-context 100 --bin-zoom 20 --outdir results/figures/diagnostics
           --cache results/sanity/signal_cache.npz
           --replot   (redraw from the cache without running the model)
Outputs: diag4b_signal_<rsid>.png (one per variant), diag4b_signal_all.pdf,
         diag4b_reproduce.tsv, diag4b.log.txt; cache .npz (not committed: *.npz is git-ignored)
Requires: alphagenome-pytorch, torch, numpy, matplotlib; internet (Ensembl) unless --replot;
run_ism_pilot.py at the repo root; sanity_common.py and tissue_profiles.py in phase2/.
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import sanity_common as sc  # noqa: E402

VARIANT_FILES = ["results/ism/scz_leads173_allfolds_ism_scores.variants.tsv",
                 "results/ism/null_scz_common_n500_ism_scores.variants.tsv",
                 "results/ism/pool_scz_tss_D4_M4_n20_ism_scores.variants.tsv"]
RISK, NONRISK, INK, MUTED, GRID, SHADE = "#d6336c", "#7a7a7a", "#191919", "#666666", "#e6e6e6", "#fff2cc"


def load_rip():
    """Import run_ism_pilot's helpers without letting it read this script's arguments."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    sys.path.insert(0, str(ROOT))
    saved = sys.argv
    sys.argv = [saved[0]]
    try:
        import run_ism_pilot as rip
    finally:
        sys.argv = saved
    return rip


def read_variants(files, wanted):
    out = {}
    for f in files:
        if not Path(f).exists():
            continue
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["rsid"] in wanted and r.get("status", "scored") == "scored" and r["rsid"] not in out:
                    out[r["rsid"]] = {**r, "source": f}
    return out


def stored_scores(variant_file, rsid):
    """Stored risk-oriented DNase scores for one SNP: {track_index: score}."""
    f = variant_file.replace(".variants.tsv", ".tsv")
    out = {}
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["rsid"] == rsid and r["modality"] == "dnase" and r["risk_oriented_score"] != "":
                out[int(r["track_index"])] = float(r["risk_oriented_score"])
    return out


def run_model(args, V, tracks):
    rip = load_rip()
    import torch
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    wpath = os.path.expanduser(args.weights)
    if not os.path.exists(wpath):
        sys.exit(f"Weights not found: {wpath}")
    print(f"Device {device}; weights {wpath} (md5 {rip.file_md5(wpath)})")
    model = rip.AlphaGenome.from_pretrained(wpath, device=device)
    model.eval()
    center = rip.SEQ_LEN // 2
    cache, repro = {}, []
    for rs, kind, role in sc.VARIANTS:
        if rs not in V:
            print(f"{rs}: not found among scored variants; skipped")
            continue
        v = V[rs]
        chrom = v["chr"].strip()
        chrom = chrom[3:] if chrom.lower().startswith("chr") else chrom
        pos = int(v["pos"])
        t0 = time.time()
        seq = rip.fetch_hg38_sequence(chrom, pos - center, pos + center - 1)
        if len(seq) != rip.SEQ_LEN or seq[center] != v["hg38_ref"]:
            sys.exit(f"{rs}: sequence check failed (length {len(seq)}, base {seq[center]!r} vs {v['hg38_ref']!r})")
        alt = seq[:center] + v["hg38_alt"] + seq[center + 1:]
        with torch.inference_mode():
            ref_out = model.predict(rip.one_hot_encode(seq).to(device), organism_index=0)
            alt_out = model.predict(rip.one_hot_encode(alt).to(device), organism_index=0)
        rp, ap = ref_out["dnase"][rip.RESOLUTION], alt_out["dnase"][rip.RESOLUTION]
        s = rip.compute_variant_effect(rp, ap, center)                 # hg38 alt vs ref, every channel
        orient = 1 if v["risk_allele"] == v["hg38_alt"] else (-1 if v["risk_allele"] == v["hg38_ref"] else 0)
        if orient == 0:
            sys.exit(f"{rs}: no risk direction (risk allele {v['risk_allele']!r}); pick another variant")
        s_risk = orient * s
        st = stored_scores(v["source"], rs)
        common = [t for t in tracks if t in st]
        diff = float(np.max(np.abs([s_risk[t] - st[t] for t in common]))) if common else float("nan")
        picks = sc.pick_tracks({t: abs(float(s_risk[t])) for t in tracks}, tracks)
        lo, hi = center - args.context, center + args.context + 1
        ti = [t for _, t in picks]
        ref_w = rp[0, lo:hi, ti].float().cpu().numpy()
        alt_w = ap[0, lo:hi, ti].float().cpu().numpy()
        risk_w, non_w = (alt_w, ref_w) if orient == 1 else (ref_w, alt_w)
        cache[rs] = {"risk": risk_w, "nonrisk": non_w, "tracks": np.array(ti),
                     "labels": np.array([lab for lab, _ in picks]), "score_now": np.array([s_risk[t] for t in ti]),
                     "score_stored": np.array([st.get(t, np.nan) for t in ti]),
                     "meta": np.array([chrom, str(pos), v["hg38_ref"], v["hg38_alt"], v["risk_allele"], kind, role])}
        repro.append({"rsid": rs, "set": kind, "tracks_compared": len(common), "max_abs_diff": diff})
        print(f"{rs}: {time.time() - t0:.0f} s; reproduces stored scores to {diff:.2e} over {len(common)} tracks")
        del ref_out, alt_out, rp, ap
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    return cache, repro


def save_cache(path, cache):
    flat = {}
    for rs, d in cache.items():
        for k, x in d.items():
            flat[f"{rs}|{k}"] = x
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **flat)


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    cache = {}
    for key in z.files:
        rs, k = key.split("|", 1)
        cache.setdefault(rs, {})[k] = z[key]
    return cache


def binned(x, y, w):
    """Mean of y in consecutive bins of w bp (display only: keeps each panel to a few hundred points,
    so thin spikes are not lost or exaggerated when drawn)."""
    n = len(y) // w
    if w <= 1 or n == 0:
        return x, y
    return x[:n * w].reshape(n, w).mean(1), y[:n * w].reshape(n, w).mean(1)


def plot(cache, tracks, args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})
    half = 501 // 2
    files = []
    with PdfPages(out / "diag4b_signal_all.pdf") as pdf:
        for rs, _, _ in sc.VARIANTS:
            if rs not in cache:
                continue
            d = cache[rs]
            chrom, pos, ref, alt, risk, kind, role = [str(x) for x in d["meta"]]
            nonrisk = alt if risk == ref else ref
            ctx = (d["risk"].shape[0] - 1) // 2
            x = np.arange(-ctx, ctx + 1)
            fig, axes = plt.subplots(3, 4, figsize=(16, 9.2), sharex="row")
            for c in range(d["risk"].shape[1]):
                t = int(d["tracks"][c])
                name, cat = tracks.get(t, ("?", "?"))
                name = name.replace("\\'", "'")
                r_, n_ = d["risk"][:, c], d["nonrisk"][:, c]
                z = np.abs(x) <= args.flank
                for row, (sel, w, scale) in enumerate(((slice(None), args.bin_context, 1000),
                                                       (z, args.bin_zoom, 1))):
                    ax = axes[row, c]
                    ax.axvspan(-half / scale, half / scale, color=SHADE, zorder=0)
                    xb, nb = binned(x[sel], n_[sel], w)
                    _, rb = binned(x[sel], r_[sel], w)
                    ax.plot(xb / scale, nb, color=NONRISK, lw=2.0, solid_capstyle="round")
                    ax.plot(xb / scale, rb, color=RISK, lw=0.9)
                    ax.axvline(0, color=INK, lw=0.6, ls=":")
                    ax.set_ylim(bottom=0)
                axes[0, c].set_title(f"{d['labels'][c]}\n{name[:30]} ({cat.replace('_', ' ')[:16]}), track {t}\n"
                                     f"s = {d['score_now'][c]:+.3f} (stored {d['score_stored'][c]:+.3f})",
                                     loc="left", fontsize=8)
                ax = axes[2, c]
                ax.axvspan(-half, half, color=SHADE, zorder=0)
                ax.plot(x[z], (r_ - n_)[z], color=INK, lw=0.8)
                ax.axhline(0, color=MUTED, lw=0.6)
                ax.axvline(0, color=INK, lw=0.6, ls=":")
            axes[0, 0].set_ylabel("predicted DNase\n(+-10 kb)")
            axes[1, 0].set_ylabel("predicted DNase\n(+-2 kb)")
            axes[2, 0].set_ylabel("risk minus non-risk\n(+-2 kb)")
            step = 1000 if args.flank >= 1500 else 500
            bt = np.arange(-(args.flank // step) * step, args.flank + 1, step)
            for c in range(4):
                for r in (1, 2):
                    axes[r, c].set_xticks(bt)
                axes[0, c].set_xlabel("kb from variant", fontsize=7.5)
                axes[1, c].set_xlabel("bp from variant", fontsize=7.5)
                axes[2, c].set_xlabel("bp from variant", fontsize=7.5)
            from matplotlib.lines import Line2D
            fig.legend(handles=[Line2D([], [], color=NONRISK, lw=2.0, label=f"non-risk allele ({nonrisk})"),
                                Line2D([], [], color=RISK, lw=0.9, label=f"risk allele ({risk})")], frameon=False, fontsize=8, ncol=2, loc="upper right",
                       bbox_to_anchor=(0.99, 0.99))
            fig.suptitle(f"{rs} ({kind}): {role}.  chr{chrom}:{pos}  hg38 {ref}>{alt}, risk allele {risk}\n"
                         "shaded = the 501 bp scoring window; s = log2 of (risk + 1) / (non-risk + 1) summed over it. "
                         f"Signal rows: mean per {args.bin_context} bp (+-10 kb) / {args.bin_zoom} bp (+-2 kb) bin, for display; "
                         "difference row: every bp",
                         x=0.01, ha="left", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            f = out / f"diag4b_signal_{rs}.png"
            fig.savefig(f, dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
            files.append(f.name)
    return files


def main():
    ap = argparse.ArgumentParser(description="Predicted DNase signal around each sanity-check variant.")
    ap.add_argument("--weights", default="~/alphagenome-weights/model_all_folds.safetensors")
    ap.add_argument("--meta", default="phase2/metadata/track_categories.tsv")
    ap.add_argument("--flank", type=int, default=2000)
    ap.add_argument("--context", type=int, default=10000)
    ap.add_argument("--bin-context", type=int, default=100, help="display bin (bp) for the +-10 kb row")
    ap.add_argument("--bin-zoom", type=int, default=20, help="display bin (bp) for the +-2 kb row; 1 = every bp")
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    ap.add_argument("--cache", default="results/sanity/signal_cache.npz")
    ap.add_argument("--replot", action="store_true", help="redraw from --cache without running the model")
    args = ap.parse_args()
    if args.flank > args.context:
        sys.exit("--flank must not exceed --context")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    tracks = sc.dnase_tracks(args.meta)

    lines = [f"plot_sanity_signal.py  {datetime.now().isoformat(timespec='seconds')}"]
    if args.replot:
        cache = load_cache(args.cache)
        lines.append(f"Replotted from {args.cache}")
    else:
        V = read_variants(VARIANT_FILES, {v for v, _, _ in sc.VARIANTS})
        cache, repro = run_model(args, V, tracks)
        save_cache(args.cache, cache)
        with open(out / "diag4b_reproduce.tsv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["rsid", "set", "tracks_compared", "max_abs_diff"], delimiter="\t",
                               lineterminator="\n")
            w.writeheader()
            for r in repro:
                w.writerow({**r, "max_abs_diff": f"{r['max_abs_diff']:.2e}"})
        lines.append(f"Weights {args.weights}; cache {args.cache}")
        lines.append("Reproducibility (max |this run - stored| over DNase tracks, risk-oriented score):")
        lines += [f"   {r['rsid']:<12}{r['set']:<6}{r['max_abs_diff']:.2e} over {r['tracks_compared']} tracks"
                  for r in repro]
        bad = [r["rsid"] for r in repro if not (r["max_abs_diff"] <= 1e-3)]
        if bad:
            lines.append(f"   WARNING: {', '.join(bad)} differ from the stored scores by more than 1e-3. Check that "
                         "--weights is the all-folds file (md5 f26622eb9042b251789b048119d6d4ab) before using these plots.")
        else:
            lines.append("   OK: every variant reproduces its stored scores to within 1e-3.")
    lines.append("Tracks shown. s_check = s recomputed from the saved signal (should equal s); "
                 "s_no_centre = the same score with the central 21 bp (variant +-10 bp) left out of the window,")
    lines.append("   i.e. how much of the score comes from the mutated base and its immediate neighbours:")
    half, mask = 501 // 2, 10
    for rs, _, _ in sc.VARIANTS:
        if rs in cache:
            d = cache[rs]
            ctx = (d["risk"].shape[0] - 1) // 2
            win = np.arange(ctx - half, ctx + half + 1)
            keep = win[np.abs(win - ctx) > mask]
            for c in range(len(d["tracks"])):
                t = int(d["tracks"][c])
                r_, n_ = d["risk"][:, c].astype(np.float64), d["nonrisk"][:, c].astype(np.float64)
                s_chk = np.log2((r_[win].sum() + 1) / (n_[win].sum() + 1))
                s_nc = np.log2((r_[keep].sum() + 1) / (n_[keep].sum() + 1))
                lines.append(f"   {rs:<12}{str(d['labels'][c]):<22} track {t:>3}  "
                             f"{tracks.get(t, ('?', '?'))[0].replace(chr(92) + chr(39), chr(39))[:34]:<35}"
                             f"s {d['score_now'][c]:+.4f}  stored {d['score_stored'][c]:+.4f}  "
                             f"s_check {s_chk:+.4f}  s_no_centre {s_nc:+.4f}")
    files = plot(cache, tracks, args, out)
    lines.append(f"Written to {out}/: " + ", ".join(files) + ", diag4b_signal_all.pdf")
    (out / "diag4b.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
