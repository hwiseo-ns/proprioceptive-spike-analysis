"""
dlc_manual_fill.py
Walk through every long gap (> MAX_GAP frames) listed in *_gaps.csv, show the
video frame, and let you click the true position - or skip and leave it empty.

Instead of clicking all 600 frames of a gap you only click ANCHOR frames
(every ANCHOR_STEP frames); the frames in between are linearly interpolated
from your clicks. Anchors you skip stay empty.

Keys
  left click : set the point for this anchor frame
  n / SPACE  : next anchor (keeps current click, or leaves empty if none)
  b          : back one anchor
  s          : skip the whole rest of this gap (leave it empty)
  u          : undo click on this frame
  q          : save and quit

Needs opencv:  pip install opencv-python
"""

import os
import cv2
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
CSV_IN      = "results/F12R_modDLC_Resnet101_Rabbit_FrontviewJun26shuffle3_snapshot_best-760_interp.csv"
GAPS_CSV    = "results/F12R_modDLC_Resnet101_Rabbit_FrontviewJun26shuffle3_snapshot_best-760_gaps.csv"
VIDEO_IN    = "data/F12R_mod.mp4"
CSV_OUT     = "results/F12R_modDLC_Resnet101_Rabbit_FrontviewJun26shuffle3_snapshot_best-760_manual.csv"

ANCHOR_STEP = 30       # click one frame every N frames inside a gap
ONLY_PARTS  = None     # e.g. ["knee", "right_wrist"] to fix just these; None = all
MIN_LENGTH  = 31       # ignore gaps shorter than this
ZOOM        = 1.0      # display scale (clicks are converted back automatically)
# ----------------------------------------------------------------------

click = {"pt": None}


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        click["pt"] = (x / ZOOM, y / ZOOM)


def main():
    df = pd.read_csv(CSV_IN, header=[0, 1, 2], index_col=0)
    scorer = df.columns.get_level_values(0)[0]
    gaps = pd.read_csv(GAPS_CSV)
    gaps = gaps[gaps.length >= MIN_LENGTH]
    if ONLY_PARTS:
        gaps = gaps[gaps.bodypart.isin(ONLY_PARTS)]
    gaps = gaps.sort_values(["bodypart", "start_frame"]).reset_index(drop=True)
    print(f"{len(gaps)} gaps to review")

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {VIDEO_IN}")
    cv2.namedWindow("manual fill", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("manual fill", on_mouse)

    quit_all = False
    for gi, g in gaps.iterrows():
        if quit_all:
            break
        bp, s, e = g.bodypart, int(g.start_frame), int(g.end_frame)
        anchors = list(range(s, e + 1, ANCHOR_STEP))
        if anchors[-1] != e:
            anchors.append(e)
        picks = {}
        i = 0
        while i < len(anchors):
            f = anchors[i]
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            if not ok:
                break
            disp = cv2.resize(frame, None, fx=ZOOM, fy=ZOOM) if ZOOM != 1 else frame.copy()

            # context: other bodyparts that ARE tracked on this frame
            for other in dict.fromkeys(df.columns.get_level_values(1)):
                if other == bp:
                    continue
                ox = df[(scorer, other, "x")].iloc[f]
                oy = df[(scorer, other, "y")].iloc[f]
                if np.isfinite(ox) and np.isfinite(oy):
                    cv2.circle(disp, (int(ox * ZOOM), int(oy * ZOOM)), 3,
                               (160, 160, 160), 1, cv2.LINE_AA)

            if f in picks:
                cv2.drawMarker(disp, (int(picks[f][0] * ZOOM), int(picks[f][1] * ZOOM)),
                               (0, 255, 0), cv2.MARKER_CROSS, 20, 2)

            cv2.putText(disp, f"[{gi+1}/{len(gaps)}] {bp}  frame {f}  "
                              f"(gap {s}-{e}, {int(g.length)}f)  anchor {i+1}/{len(anchors)}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(disp, "click=set  n=next  b=back  u=undo  s=skip gap  q=save+quit",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("manual fill", disp)

            k = cv2.waitKey(20) & 0xFF
            if click["pt"] is not None:
                picks[f] = click["pt"]
                click["pt"] = None
                continue
            if k in (ord("n"), 32):
                i += 1
            elif k == ord("b"):
                i = max(0, i - 1)
            elif k == ord("u"):
                picks.pop(f, None)
            elif k == ord("s"):
                break
            elif k == ord("q"):
                quit_all = True
                break

        # write the clicked anchors and interpolate between them
        if len(picks) >= 1:
            fr = sorted(picks)
            for f, (px, py) in picks.items():
                df.loc[f, (scorer, bp, "x")] = px
                df.loc[f, (scorer, bp, "y")] = py
                df.loc[f, (scorer, bp, "likelihood")] = 1.0     # hand-labelled
            if len(fr) >= 2:
                target = np.arange(fr[0], fr[-1] + 1)
                xi = np.interp(target, fr, [picks[f][0] for f in fr])
                yi = np.interp(target, fr, [picks[f][1] for f in fr])
                for t, xv, yv in zip(target, xi, yi):
                    if t not in picks:
                        df.loc[t, (scorer, bp, "x")] = xv
                        df.loc[t, (scorer, bp, "y")] = yv
                        df.loc[t, (scorer, bp, "likelihood")] = 0.99  # from manual anchors
            print(f"  {bp} {s}-{e}: {len(picks)} anchors -> filled {fr[0]}-{fr[-1]}")
        else:
            print(f"  {bp} {s}-{e}: left empty")

    cap.release()
    cv2.destroyAllWindows()
    df.to_csv(CSV_OUT)
    print("wrote", CSV_OUT)


if __name__ == "__main__":
    main()
