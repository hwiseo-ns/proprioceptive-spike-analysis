"""
dlc_overlay_video.py
Merge the cleaned coordinates back onto the raw mp4.

Colour code
  filled circle   = measured point (likelihood > P_CUTOFF)
  hollow circle   = interpolated point
  nothing drawn   = still missing (long gap) + the part name is listed in red
                    in the corner so you can see what is unlabelled

Needs only opencv:  pip install opencv-python
"""

import os
import cv2
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
VIDEO_IN  = "data/F12R_mod.mp4"
CSV_IN    = "results/F12R_modDLC_Resnet101_Rabbit_FrontviewJun26shuffle3_snapshot_best-760_interp.csv"
VIDEO_OUT = "results/F12R_mod_labeled.mp4"

P_CUTOFF   = 0.60
DOT_RADIUS = 5
THICKNESS  = 2
TRAIL      = 0          # frames of motion trail per bodypart; 0 = off
DRAW_SKELETON = True
SKELETON = [            # edit to your rabbit rig
    ("knee", "ankle"),
    ("ankle", "tiptoe"),
    ("tiptoe", "toe_left"),
    ("tiptoe", "toe_right"),
    ("left_wrist", "teeth"),
    ("right_wrist", "teeth"),
    ("testicle", "anus"),
]
FRAME_RANGE = None      # None = whole video, or (start, end) to preview a clip
# ----------------------------------------------------------------------


def colors(n):
    """distinct BGR colours from a matplotlib-style hsv sweep"""
    hsv = np.stack([np.linspace(0, 179, n, dtype=np.uint8),
                    np.full(n, 255, np.uint8),
                    np.full(n, 255, np.uint8)], axis=1)[None, :, :]
    return [tuple(int(c) for c in bgr) for bgr in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]]


def main():
    df = pd.read_csv(CSV_IN, header=[0, 1, 2], index_col=0)
    scorer = df.columns.get_level_values(0)[0]
    bodyparts = list(dict.fromkeys(df.columns.get_level_values(1)))
    cmap = dict(zip(bodyparts, colors(len(bodyparts))))

    X = {bp: df[(scorer, bp, "x")].to_numpy(float) for bp in bodyparts}
    Y = {bp: df[(scorer, bp, "y")].to_numpy(float) for bp in bodyparts}
    P = {bp: df[(scorer, bp, "likelihood")].to_numpy(float) for bp in bodyparts}

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {VIDEO_IN}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video {W}x{H} @{fps:.2f}fps, {n_video} frames | csv rows: {len(df)}")
    if n_video != len(df):
        print("  ! frame count mismatch - the csv may belong to a different video")

    f0, f1 = FRAME_RANGE if FRAME_RANGE else (0, min(n_video, len(df)))
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    writer = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    for f in range(f0, f1):
        ok, frame = cap.read()
        if not ok:
            break

        pts = {}
        for bp in bodyparts:
            x, y = X[bp][f], Y[bp][f]
            if np.isfinite(x) and np.isfinite(y):
                pts[bp] = (int(round(x)), int(round(y)))

        if DRAW_SKELETON:
            for a, b in SKELETON:
                if a in pts and b in pts:
                    cv2.line(frame, pts[a], pts[b], (200, 200, 200), 1, cv2.LINE_AA)

        missing = []
        for bp in bodyparts:
            if bp not in pts:
                missing.append(bp)
                continue
            measured = P[bp][f] > P_CUTOFF
            cv2.circle(frame, pts[bp], DOT_RADIUS, cmap[bp],
                       -1 if measured else THICKNESS, cv2.LINE_AA)
            if TRAIL:
                s = max(f0, f - TRAIL)
                tr = np.stack([X[bp][s:f + 1], Y[bp][s:f + 1]], axis=1)
                tr = tr[np.isfinite(tr).all(axis=1)].astype(np.int32)
                if len(tr) > 1:
                    cv2.polylines(frame, [tr], False, cmap[bp], 1, cv2.LINE_AA)

        cv2.putText(frame, f"frame {f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if missing:
            cv2.putText(frame, "missing: " + ", ".join(missing), (10, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

        writer.write(frame)
        if (f - f0) % 500 == 0:
            print(f"  {f}/{f1}", end="\r")

    cap.release()
    writer.release()
    print("\nwrote", VIDEO_OUT)


if __name__ == "__main__":
    main()
