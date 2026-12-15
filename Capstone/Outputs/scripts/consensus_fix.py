"""Remove ghosted walls by re-registering frames to a multi-visit consensus surface, then re-fuse.

Ghosting = a group of frames (often one visit to a spot, sometimes several look-alike visits) placed
0.2-0.5 m off; their copy of a wall is fused next to the real one. dense_refine.py cannot fix that:
its pair ICP starts from the current poses with a 150 mm window, and the copy agrees with itself.

Here the capture is cut into "visits" (CHUNK consecutive frames). A surface voxel's support = number
of distinct visits that see surface there. The consensus model keeps a voxel only when its support is
>= RATIO x the best support within +-NEIGH mm sideways (same height band): a copy seen by 1-3 visits
next to the real wall seen by 6-10 visits is dropped. Every frame is then ICP-registered (point-to-
plane, Tukey; 500 -> 150 -> 50 mm windows) to the consensus built WITHOUT its own visit and the
neighbouring ones, and the new pose is accepted only when the share of its points within 50 mm of
the consensus rises clearly. Two rounds (the consensus is rebuilt after the first).

    .venv\\Scripts\\python scripts\\consensus_fix.py --poses outputs\\10_main_colmap\\house\\refined_far\\house_camera_poses.csv \
        --out outputs\\10_main_colmap\\house\\consensus --max-depth-mm 8000

Uses the per-frame dense clouds cached by dense_refine.py (outputs/cache/dense_refine_house.pkl).
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT_DIR, MM_PER_INCH  # noqa: E402

import pipeline_ps as pp  # noqa: E402
import reconstruct as rc  # noqa: E402
import sfm_core as sc  # noqa: E402
from siding import SLAT_IN  # noqa: E402
from dense_refine import frame_offsets  # noqa: E402

VOX = 50.0


def read_poses(path):
    out = {}
    for r in csv.DictReader(open(path)):
        M = np.eye(4)
        M[:3, :3] = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
        M[:3, 3] = [float(r[k]) for k in ("cx_mm", "cy_mm", "cz_mm")]
        out[r["frame"]] = M                                  # world_from_cam
    return out


def chunk_voxels(W, chunk_of):
    """Unique surface voxels seen by each visit."""
    by = {}
    for n, X in W.items():
        by.setdefault(chunk_of[n], []).append(np.floor(X / VOX).astype(np.int64))
    return {c: np.unique(np.vstack(v), axis=0) for c, v in by.items()}


def consensus(CV, ratio, neigh_mm, exclude=()):
    """Voxel keys (N,3 int) of the consensus surface, from visits not in exclude."""
    V, cnt = np.unique(np.vstack([v for c, v in CV.items() if c not in exclude]), axis=0,
                       return_counts=True)                       # support = number of visits
    lo = V.min(0)
    G = np.zeros(tuple(V.max(0) - lo + 1), np.uint8)
    G[tuple((V - lo).T)] = np.minimum(cnt, 255)
    r = int(neigh_mm / VOX)
    best = ndimage.maximum_filter(G, size=(2 * r + 1, 2 * r + 1, 3))
    keep = (cnt >= 2) & (cnt >= ratio * best[tuple((V - lo).T)])
    return V[keep]


def model_cloud(V):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector((V + 0.5) * VOX))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * VOX, max_nn=30))
    return pc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="house")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=20, help="frames per visit")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--neigh-mm", type=float, default=450.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--min-gain", type=float, default=0.12, help="required rise of the inlier share")
    ap.add_argument("--max-move-mm", type=float, default=800.0)
    ap.add_argument("--max-rot-deg", type=float, default=8.0)
    ap.add_argument("--max-depth-mm", type=float, default=8000.0)
    ap.add_argument("--support-mm", type=float, default=40.0)
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--no-fuse", action="store_true")
    ap.add_argument("--suspects", default=None,
                    help="text file of frame names placed off as a self-consistent group (e.g. look-alike "
                         "views): they are left out of every consensus and registered onto the rest")
    ap.add_argument("--only-suspects", action="store_true", help="re-register only the suspect frames")
    ap.add_argument("--drop", default=None,
                    help="text file of frame names left out of the fusion (poses too far off for ICP to repair)")
    a = ap.parse_args()
    t0 = time.time()
    obj = a.object
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    F = pp.Frames(obj, exclude=rc.parse_exclude(obj, "default"))
    name = {k: f"{f.dataset}_{f.index:06d}" for k, f in enumerate(F.frames)}
    fi_of = {v: k for k, v in name.items()}
    T = read_poses(a.poses)
    cache = pickle.loads((OUT_DIR / "cache" / f"dense_refine_{obj}.pkl").read_bytes())
    cam = {}
    for fi, (P, Nn) in cache["clouds"].items():
        if name[fi] in T:
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
            pc.normals = o3d.utility.Vector3dVector(Nn)
            cam[name[fi]] = pc
    frames = sorted(cam)
    chunks = sorted({(n.split("_")[0], int(n.split("_")[1]) // a.chunk) for n in frames})
    cid = {c: i for i, c in enumerate(chunks)}
    chunk_of = {n: cid[(n.split("_")[0], int(n.split("_")[1]) // a.chunk)] for n in frames}
    print(f"{len(frames)} frames with cached clouds, {len(chunks)} visits of {a.chunk} frames", flush=True)

    def world(n, M):
        return np.asarray(cam[n].points) @ M[:3, :3].T + M[:3, 3]

    sus = set(open(a.suspects).read().split()) if a.suspects else set()
    log = []
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane(o3d.pipelines.registration.TukeyLoss(k=80.0))
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40)
    for rnd in range(a.rounds):
        W = {n: world(n, T[n]) for n in frames}
        CV = chunk_voxels({n: X for n, X in W.items() if n not in sus}, chunk_of)
        # one consensus per visit (leaving out that visit and its neighbours), built lazily
        models = {}
        changed = 0
        for n in frames:
            if a.only_suspects and n not in sus:
                continue
            c = chunk_of[n]
            if c not in models:
                ex = {c - 1, c, c + 1}
                V = consensus(CV, a.ratio, a.neigh_mm, exclude=ex)
                models[c] = (model_cloud(V), cKDTree((V + 0.5) * VOX))
            mdl, tree = models[c]
            d0, _ = tree.query(W[n], distance_upper_bound=600)
            ov = d0 < 600
            if ov.sum() < 150:
                continue
            in0 = float(np.mean(d0[ov] < 50))
            # register cam cloud -> world consensus, starting from the current pose
            M = T[n].copy()
            for win in (500.0, 150.0, 50.0):
                r = o3d.pipelines.registration.registration_icp(cam[n], mdl, win, M, est, crit)
                M = np.asarray(r.transformation).copy()
            d1, _ = tree.query(world(n, M), distance_upper_bound=600)
            ov1 = d1 < 600
            in1 = float(np.mean(d1[ov1] < 50)) if ov1.sum() else 0.0
            dT = np.linalg.inv(T[n]) @ M
            mv = float(np.linalg.norm(M[:3, 3] - T[n][:3, 3]))
            rot = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
            gain = a.min_gain / 2 if n in sus else a.min_gain
            ok = in1 >= in0 + gain and in1 >= 0.35 and mv <= a.max_move_mm and rot <= a.max_rot_deg
            if ok:
                log.append(dict(round=rnd, frame=n, inlier_before=in0, inlier_after=in1, move_mm=mv, rot_deg=rot))
                T[n] = M
                changed += 1
        print(f"round {rnd}: {changed} frames re-registered ({time.time() - t0:.0f}s)", flush=True)
        for e in log:
            if e["round"] == rnd:
                print(f"   {e['frame']}: inliers {e['inlier_before']:.2f} -> {e['inlier_after']:.2f}, "
                      f"moved {e['move_mm']:.0f} mm / {e['rot_deg']:.1f} deg")
        if not changed:
            break
    json.dump(log, open(out / "reregistered.json", "w"), indent=1)

    # poses CSV in the same (input) frame, for inspection
    with (out / "poses_consensus_inputframe.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "cx_mm", "cy_mm", "cz_mm"] + [f"r{i}{j}" for i in range(3) for j in range(3)])
        for n in frames:
            w.writerow([n, *np.round(T[n][:3, 3], 2), *np.round(T[n][:3, :3].ravel(), 6)])
    if a.no_fuse:
        return

    # re-fuse exactly as dense_refine.py step 5
    delta = frame_offsets(F, obj)
    drop = set(open(a.drop).read().split()) if a.drop else set()
    fis = [fi_of[n] for n in frames if n not in drop]
    print(f"fusing {len(fis)} frames ({len(drop & set(frames))} dropped)", flush=True)
    Rw = {fi_of[n]: T[n][:3, :3].T for n in frames}
    tw = {fi_of[n]: -T[n][:3, :3].T @ T[n][:3, 3] for n in frames}
    vox = rc.DEFAULTS[obj]["voxel"]
    up = sc.up_vector(Rw)
    fus, sid = pp.fuse(F, Rw, tw, fis, vox, a.max_depth_mm, SLAT_IN[obj] * MM_PER_INCH, up=up,
                       doffs={f: float(delta[f]) for f in fis}, validation_every=max(1, len(fis) // 80),
                       support_mm=a.support_mm)
    pts, rgb, view, _ = fus.result(min_frames=a.min_views)
    ex = pp.export(out, obj, pts, rgb, view, vox, up, F, Rw, tw, fis, make_mesh=False)
    pp.write_siding_csv(out / f"{obj}_siding_validation.csv", sid)
    summ, stxt = pp.siding_lines(obj, sid, min_strength=4.0)
    print("  " + stxt)
    (out / "report.json").write_text(json.dumps({
        "object": obj, "source_poses": str(a.poses), "n_frames": len(fis), "dropped": sorted(drop & set(frames)), "reregistered": len(log),
        "chunk": a.chunk, "ratio": a.ratio, "neigh_mm": a.neigh_mm, "fusion_max_depth_mm": a.max_depth_mm,
        "min_views": a.min_views, "support_mm": a.support_mm, "siding": summ, "cloud": str(ex["cloud"]),
        "runtime_s": time.time() - t0}, indent=1, default=float))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
