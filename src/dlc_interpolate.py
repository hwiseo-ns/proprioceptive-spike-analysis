"""
dlc_interpolate.py
Clean a DeepLabCut 'analyze_videos' CSV:
  1. drop low-likelihood points
  2. drop physically impossible jumps (teleporting labels)
  3. interpolate SHORT gaps from neighbouring frames
  4. leave LONG gaps (> MAX_GAP frames) empty  -> reported for manual fixing
  5. light Savitzky-Golay smoothing inside continuous segments only

Outputs
  <name>_interp.csv   same DLC 3-row-header format (empty cells = still missing)
  <name>_interp.h5    same data, for DLC's create_labeled_video (optional)
  <name>_gaps.csv     table of every long gap you need to decide manually
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
CSV_IN     = "data/F12R_modDLC_Resnet101_Rabbit_FrontviewJun26shuffle3_snapshot_best-760.csv"

OUT_DIR    = "results"

P_CUTOFF   = 0.60    # likelihood below this = "uncertain" -> treated as missing
MAX_JUMP   = 40      # px between consecutive frames; above this = tracking jump
MAX_GAP    = 30      # frames; gaps longer than this are NOT interpolated
METHOD     = "linear"   # "linear" | "cubic" | "pchip"  (cubic needs >=4 anchors)
SMOOTH     = True
SG_WINDOW  = 11      # odd, in frames
SG_ORDER   = 3
# ----------------------------------------------------------------------


def load_dlc(path):
    df = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    df.index.name = "frame"
    return df


def runs_of_true(mask):
    """yield (start, end_inclusive, length) for each run of True in a 1-D bool array."""
    m = np.asarray(mask).astype(bool)
    if m.size == 0:
        return
    d = np.diff(m.astype(np.int8))
    starts = list(np.where(d == 1)[0] + 1)
    ends = list(np.where(d == -1)[0])
    if m[0]:
        starts = [0] + starts
    if m[-1]:
        ends = ends + [m.size - 1]
    for s, e in zip(starts, ends):
        yield s, e, e - s + 1


def despike(x, y, max_jump):
    """
    Remove teleporting points. A point is rejected when it is far from BOTH
    its previous and next valid neighbour (a real fast movement is far from
    only one of them, an isolated spike is far from both).
    Runs a couple of passes so double-frame spikes are caught too.
    """
    x = x.copy()
    y = y.copy()
    for _ in range(3):
        idx = np.where(~np.isnan(x))[0]
        if len(idx) < 3:
            break
        px, py = x[idx], y[idx]
        d = np.hypot(np.diff(px), np.diff(py))          # distance to next valid
        dprev = np.concatenate(([0.0], d))
        dnext = np.concatenate((d, [0.0]))
        bad = (dprev > max_jump) & (dnext > max_jump)
        if not bad.any():
            break
        x[idx[bad]] = np.nan
        y[idx[bad]] = np.nan
    return x, y


def interp_short_gaps(v, max_gap, method):
    """Interpolate interior NaN runs shorter than or equal to max_gap. Never extrapolates."""
    s = pd.Series(v)
    filled = s.interpolate(method=method, limit_area="inside")
    out = s.copy()
    for st, en, ln in runs_of_true(s.isna().values):
        if st == 0 or en == len(s) - 1:      # leading / trailing -> never invent data
            continue
        if ln <= max_gap:
            out.iloc[st:en + 1] = filled.iloc[st:en + 1]
    return out.values


def smooth_segments(v, window, order):
    """Savitzky-Golay applied per continuous (non-NaN) segment, so gaps don't bleed."""
    out = v.copy()
    for st, en, ln in runs_of_true(~np.isnan(v)):
        if ln < order + 2:
            continue
        w = min(window, ln if ln % 2 == 1 else ln - 1)
        if w <= order:
            continue
        out[st:en + 1] = savgol_filter(v[st:en + 1], w, order)
    return out


def main():
    df = load_dlc(CSV_IN)
    scorer = df.columns.get_level_values(0)[0]
    bodyparts = list(dict.fromkeys(df.columns.get_level_values(1)))
    n = len(df)
    out = df.copy().astype(float)
    report = []

    for bp in bodyparts:
        x = df[(scorer, bp, "x")].astype(float).values.copy()
        y = df[(scorer, bp, "y")].astype(float).values.copy()
        p = df[(scorer, bp, "likelihood")].astype(float).values.copy()

        n_raw_missing = int(np.isnan(x).sum())

        # 1. likelihood gate
        low = p < P_CUTOFF
        x[low] = np.nan
        y[low] = np.nan
        n_lowp = int(low.sum())

        # 2. jump removal
        before = np.isnan(x).sum()
        x, y = despike(x, y, MAX_JUMP)
        n_jump = int(np.isnan(x).sum() - before)

        # 3. gaps: measure BEFORE filling so the report is about the raw holes
        gaps = list(runs_of_true(np.isnan(x)))
        long_gaps = [(s, e, l) for s, e, l in gaps if l > MAX_GAP]

        x = interp_short_gaps(x, MAX_GAP, METHOD)
        y = interp_short_gaps(y, MAX_GAP, METHOD)

        # 4. smoothing
        if SMOOTH:
            x = smooth_segments(x, SG_WINDOW, SG_ORDER)
            y = smooth_segments(y, SG_WINDOW, SG_ORDER)

        # likelihood bookkeeping: filled frames get 1.0 flag-ish value,
        # still-missing frames get 0. Original values kept where trusted.
        p_out = p.copy()
        interpolated = (~np.isnan(x)) & low
        p_out[interpolated] = P_CUTOFF          # marks "estimated, not measured"
        p_out[np.isnan(x)] = 0.0

        out[(scorer, bp, "x")] = x
        out[(scorer, bp, "y")] = y
        out[(scorer, bp, "likelihood")] = p_out

        still_missing = int(np.isnan(x).sum())
        print(f"{bp:12s} low-p {n_lowp:6d}  jumps {n_jump:5d}  "
              f"long gaps {len(long_gaps):4d}  still empty {still_missing:6d} "
              f"({100*still_missing/n:.1f}%)")

        for s, e, l in long_gaps:
            report.append(dict(bodypart=bp, start_frame=s, end_frame=e, length=l,
                               action="MANUAL / left empty"))

    base = os.path.splitext(os.path.basename(CSV_IN))[0]
    csv_out = os.path.join(OUT_DIR, base + "_interp.csv")
    out.to_csv(csv_out),
    print("\nwrote", csv_out)

    gap_out = os.path.join(OUT_DIR, base + "_gaps.csv")
    gdf = pd.DataFrame(report, columns=["bodypart", "start_frame", "end_frame",
                                        "length", "action"])
    gdf.to_csv(gap_out, index=False)
    print("wrote", gap_out, f"({len(gdf)} long gaps > {MAX_GAP} frames)")


if __name__ == "__main__":
    main()
