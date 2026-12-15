"""MAIN PROGRAM - metric 3D reconstruction from the Ardu1/Ardu2 stereo rig -> PLY + STL.

    .venv\\Scripts\\python scripts\\reconstruct.py --object model
    .venv\\Scripts\\python scripts\\reconstruct.py --object house          (house1 + house2 merged)
    .venv\\Scripts\\python scripts\\reconstruct.py --object garage         (garage1 + garage2 merged)
    options: --stereo raft|sgbm   --voxel-mm 6   --max-depth-mm 5000   --min-views 2   --no-mesh

Pipeline
  1. Pair loading: left/right matched by capture number; frames with a missing partner,
     failed saves, large sync gaps or motion blur are skipped (reported, never fatal).
  2. Rectification with the stereo calibration (scripts/calibrate.py).
  3. Pair consistency check: unconstrained SIFT matches must lie on epipolar lines, which
     rejects pairs whose two images were not taken at the same rig position.
  4. Sparse stereo SIFT features with metric 3D (known 177.8 mm baseline).
  5. Frame-to-frame registration: sequential neighbours + bag-of-words retrieval (loop
     closures and merging of separate capture sessions), PnP-RANSAC + 3D-3D check.
  6. Global pose initialisation over a maximum spanning tree, then full stereo bundle
     adjustment (left + right reprojection -> scale fixed by the baseline, no drift in scale).
  7. Dense disparity per frame (RAFT-Stereo by default, SGBM optional), left-right check,
     edge/flying-pixel removal.
  8. Multi-view voxel fusion of all depth maps in the BA poses (depth-weighted averaging;
     a voxel must be seen from >= 2 frames).
  9. Export: coloured point cloud (PLY, mm) then Poisson surface mesh (PLY + STL, mm),
     gravity-aligned (+Z up, ground at z=0). Camera poses CSV.
 10. Validation: siding course height measured automatically in many frames, compared to
     the tape-measure ground truth (8 in house / 10.75 in garage / 4 in model).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from common import RUN_DIRS, CALIB_DIR, DATA_CALIB_FILE, ALIGN_DIR  # noqa: E402
from common import (OBJECTS, OUT_DIR, StereoRig, object_pairs, filter_blurry, read_image,  # noqa: E402
                    sgbm_disparity, depth_edge_mask, MM_PER_INCH)
import sfm_core as sc  # noqa: E402
from meshing import export_cloud_and_mesh  # noqa: E402
from siding import SLAT_IN, measure_frame_ortho, robust_summary  # noqa: E402

DEFAULTS = {  # per object: voxel (mm), max depth (mm)
    "model": dict(voxel=4.0, max_depth=3500.0),
    "house": dict(voxel=8.0, max_depth=5500.0),
    "garage": dict(voxel=8.0, max_depth=5500.0),
}


# ------------------------------------------------------------------ caching
class DisparityCache:
    def __init__(self, backend, rig, cache_root):
        self.backend, self.rig, self.root = backend, rig, cache_root / f"disp_{backend}_vc"
        self._net = None

    def _compute(self, lr, rr):
        if self.backend == "raft":
            if self._net is None:
                from neural_stereo import RaftStereo
                self._net = RaftStereo("middlebury", lr_tol=1.5)
            return self._net(lr, rr)
        return sgbm_disparity(lr, rr, num_disp=448, min_disp=16, block=7, lr_tol=1.5)

    def get(self, pair, lr, rr, vcorr=(0.0, 0.0, 0.0)):
        """Disparity of the rectified pair after the per-pair vertical correction."""
        rr = sc.correct_right_image(rr, vcorr, self.rig)
        path = self.root / pair.dataset / f"{pair.index:06d}.png"
        if path.exists():
            d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 32.0
            d[d <= 0] = np.nan
            return d
        d = self._compute(lr, rr)
        path.parent.mkdir(parents=True, exist_ok=True)
        enc = np.nan_to_num(d * 32.0, nan=0).clip(0, 65535).astype(np.uint16)
        cv2.imwrite(str(path), enc)
        return np.where(enc > 0, enc / 32.0, np.nan).astype(np.float32)  # same precision as cache


def load_features(pair, rig, vmask, cache_root):
    path = cache_root / "features_vc" / pair.dataset / f"{pair.index:06d}.npz"
    if path.exists():
        z = np.load(path)
        if z["kp"].size == 0:
            return None, float(z["epi"])
        return sc.FrameFeatures(z["kp"], z["ur"], z["xyz"], z["desc"].astype(np.float32),
                                float(z["epi"]), int(z["nraw"]), tuple(z["vcorr"])), float(z["epi"])
    L, R = read_image(pair.left), read_image(pair.right)
    path.parent.mkdir(parents=True, exist_ok=True)
    if L is None or R is None or L.shape != R.shape:
        np.savez(path, kp=np.zeros((0, 2)), ur=0, xyz=0, desc=0, epi=0.0, nraw=0)
        return None, 0.0
    lr, rr = rig.rectify(L, R)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    gl = clahe.apply(cv2.cvtColor(lr, cv2.COLOR_BGR2GRAY))
    gr = clahe.apply(cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY))
    f = sc.stereo_features(gl, gr, rig, vmask)
    if f is None:
        np.savez(path, kp=np.zeros((0, 2)), ur=0, xyz=0, desc=0, epi=0.0, nraw=0)
        return None, 0.0
    np.savez(path, kp=f.kp, ur=f.ur, xyz=f.xyz, desc=f.desc.astype(np.float16),
             epi=f.epi_ratio, nraw=f.n_raw, vcorr=np.array(f.vcorr))
    return f, f.epi_ratio


def rig_state_groups(vcorr, gap_px=1.5):
    """Cluster frames by their per-pair vertical offset 'a' (rig mount states)."""
    fr = sorted(vcorr)
    a = np.array([vcorr[f][0] for f in fr])
    order = np.argsort(a)
    cut = np.nonzero(np.diff(a[order]) > gap_px)[0]
    labels = np.zeros(len(a), int)
    for k, c in enumerate(cut):
        labels[order[c + 1:]] = k + 1
    cent = [float(np.median(a[labels == g])) for g in range(labels.max() + 1)]
    return {f: int(l) for f, l in zip(fr, labels)}, cent


# --------------------------------------------------------------------- main
def run(obj, args):
    t0 = time.time()
    out = RUN_DIRS["main"] / obj
    out.mkdir(parents=True, exist_ok=True)
    cache = OUT_DIR / "cache"
    rig = StereoRig()
    vmask = rig.valid_mask()
    K = rig.K_rect
    log = {"object": obj, "datasets": OBJECTS[obj], "stereo": args.stereo,
           "baseline_mm": rig.baseline_mm, "focal_px": rig.f}
    print(f"\n=== {obj}: {OBJECTS[obj]}  (baseline {rig.baseline_mm:.2f} mm, f {rig.f:.1f} px)")

    # 1. pairs ---------------------------------------------------------------
    pairs = object_pairs(obj, max_sync_ms=args.max_sync_ms)
    n_listed = len(pairs)
    pairs, _ = filter_blurry(pairs, rel_threshold=args.blur_rel)
    if args.step > 1:
        pairs = pairs[::args.step]
    # 3/4. features + pair consistency -------------------------------------------
    feats, frames, rejected = [], [], {"pair_inconsistent": 0, "no_features": 0}
    for n, p in enumerate(pairs):
        f, epi = load_features(p, rig, vmask, cache)
        if f is None or len(f.kp) < 40:
            rejected["no_features"] += 1
            continue
        if epi < args.min_epi:
            rejected["pair_inconsistent"] += 1
            continue
        feats.append(f)
        frames.append(p)
        if n % 50 == 0:
            print(f"  features {n}/{len(pairs)}  ({len(f.kp)} stereo kps, epi {epi:.2f})", flush=True)
    print(f"frames usable: {len(frames)} of {n_listed} matched pairs; rejected {rejected}")
    log.update(n_pairs_matched=n_listed, n_frames_feature_ok=len(frames), rejected=rejected)
    if len(frames) < 3:
        raise SystemExit("Too few usable frames")

    # 5. edges -------------------------------------------------------------------
    cand = set()
    for a in range(len(frames)):
        for k in range(1, args.window + 1):
            b = a + k
            if b < len(frames) and frames[b].dataset == frames[a].dataset:
                cand.add((a, b))
    voc = sc.build_vocab([f.desc for f in feats])
    H = sc.bow_vectors([f.desc for f in feats], voc)
    S = H @ H.T
    np.fill_diagonal(S, -1)
    for a in range(len(frames)):
        for b in np.argsort(-S[a])[: args.retrieval_k]:
            if abs(int(b) - a) > args.window or frames[b].dataset != frames[a].dataset:
                cand.add((min(a, int(b)), max(a, int(b))))
    print(f"testing {len(cand)} candidate frame pairs...", flush=True)
    edges = []
    for n, (a, b) in enumerate(sorted(cand)):
        r = sc.relative_pose(feats[a], feats[b], K, min_inliers=args.min_inliers)
        if r is not None:
            edges.append(sc.Edge(a, b, r[0], r[1], r[2]))
        if n % 1000 == 0 and n:
            print(f"  {n}/{len(cand)} tested, {len(edges)} verified", flush=True)
    cross = sum(frames[e.i].dataset != frames[e.j].dataset for e in edges)
    print(f"verified edges: {len(edges)} (cross-session: {cross})")
    log.update(n_edges=len(edges), n_cross_session_edges=cross)

    # 6. poses + BA, per connected component --------------------------------------------
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if edges:
        A = coo_matrix((np.ones(len(edges)), ([e.i for e in edges], [e.j for e in edges])),
                       shape=(len(frames), len(frames)))
        _, labels = connected_components(A, directed=False)
    else:
        labels = np.arange(len(frames))
    sizes = np.bincount(labels)
    comps = [c for c in np.argsort(-sizes) if sizes[c] >= args.min_component][: args.max_components]
    print(f"connected components (frames): {sorted(sizes[sizes > 1].tolist(), reverse=True)[:12]}, "
          f"isolated frames: {int((sizes == 1).sum())}; reconstructing {len(comps)} component(s)")
    if cross == 0 and len(OBJECTS[obj]) > 1:
        print("  WARNING: no verified links between capture sessions; they stay separate parts.")
    log.update(component_sizes=sorted(sizes[sizes > 1].tolist(), reverse=True))
    log["parts"] = []
    for rank, c in enumerate(comps):
        members = set(np.nonzero(labels == c)[0].tolist())
        sub = [e for e in edges if e.i in members and e.j in members]
        name = obj if rank == 0 else f"{obj}_part{rank + 1}"
        print(f"\n--- {name}: {len(members)} frames ({sorted({frames[m].dataset for m in members})})")
        part = reconstruct_part(name, sub, feats, frames, rig, vmask, K, cache, out, args, obj)
        log["parts"].append(part)
    log["runtime_s"] = time.time() - t0
    (out / "report.json").write_text(json.dumps(log, indent=2, default=float))
    lines = [f"Object: {obj}  datasets {OBJECTS[obj]}  stereo backend: {args.stereo}",
             f"Matched pairs: {n_listed}; usable after blur/consistency: {len(frames)} "
             f"(rejected {rejected})",
             f"Verified frame links: {len(edges)} (cross-session {cross}); components "
             f"{log['component_sizes'][:8]}"]
    for part in log["parts"]:
        lines += ["", *part["lines"]]
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def reconstruct_part(name, edges, feats, frames, rig, vmask, K, cache, out, args, obj):
    log = {"name": name}
    Rw, tw, _, _ = sc.init_poses(len(frames), edges)
    ok = set(Rw)
    fixed = min(ok)
    tracks = sc.build_tracks(feats, edges, ok, max_per_frame=args.max_tracks_per_frame)
    groups, gcent = rig_state_groups({f: feats[f].vcorr for f in ok})
    print(f"rig mount states (vertical offset clusters, px): {np.round(gcent, 2).tolist()} "
          f"frames per state: {np.bincount(list(groups.values())).tolist()}")
    log["rig_states_vertical_offset_px"] = gcent
    doffs = np.zeros(len(gcent))
    for rnd in range(2):
        Rw, tw, pts, info = sc.bundle_adjust(Rw, tw, feats, tracks, rig, fixed,
                                             max_nfev=args.ba_iters,
                                             estimate_doffs=not args.no_doffs, doffs0=doffs,
                                             groups=groups)
        doffs = info["doffs"]
        bad = info["obs_err"] > args.ba_outlier_px
        print(f"  BA round {rnd}: {bad.mean()*100:.1f}% observations > {args.ba_outlier_px}px")
        # remove outlier observations and rebuild tracks
        badset = set(zip(info["obs_f"][bad].tolist(), info["obs_p"][bad].tolist()))
        new = []
        for p, tr in enumerate(tracks):
            tr2 = [(f, k) for f, k in tr if (f, p) not in badset]
            if len(tr2) >= 2:
                new.append(tr2)
        tracks = new
    # frame support after BA
    support = np.bincount(info["obs_f"][~bad], minlength=len(frames))
    good_frames = [f for f in sorted(Rw) if support[f] >= args.min_frame_obs]
    print(f"frames with >= {args.min_frame_obs} BA inlier observations: {len(good_frames)}")
    # dense depth must use the same disparity offsets the BA found (per rig state)
    base_doffs = rig.doffs
    log["ba_disparity_offset_px"] = np.asarray(doffs).tolist()
    log.update(n_frames_connected=len(ok), n_frames_final=len(good_frames),
               ba_median_err_px=float(np.median(info["obs_err"][~bad])),
               ba_rms_err_px=float(np.sqrt(np.mean(info["obs_err"][~bad] ** 2))))

    # gravity alignment
    up = sc.up_vector({f: Rw[f] for f in good_frames})
    Rup = sc.align_up_rotation(up)

    # 7/8. dense stereo + multi-view point fusion ----------------------------------
    vox = args.voxel_mm or DEFAULTS[obj]["voxel"]
    maxd = args.max_depth_mm or DEFAULTS[obj]["max_depth"]
    fusion = sc.PointFusion(vox)
    dcache = DisparityCache(args.stereo, rig, cache)
    siding_results = []
    expected = SLAT_IN[obj] * MM_PER_INCH
    val_every = max(1, len(good_frames) // args.validation_frames)
    print(f"dense stereo ({args.stereo}) + fusion of {len(good_frames)} frames "
          f"(voxel {vox} mm, max depth {maxd} mm)...", flush=True)
    for n, fi in enumerate(good_frames):
        p = frames[fi]
        L, R = read_image(p.left), read_image(p.right)
        lr, rr = rig.rectify(L, R)
        disp = dcache.get(p, lr, rr, feats[fi].vcorr)
        rig.doffs = base_doffs + doffs[groups[fi]]
        xyz, okm = rig.disparity_to_points(disp, vmask)
        okm &= depth_edge_mask(xyz[..., 2], max_rel_jump=0.015)
        okm &= (xyz[..., 2] > 400) & (xyz[..., 2] < maxd)
        v, u = np.nonzero(okm)
        Pc = xyz[v, u]
        Pw = (Pc - tw[fi]) @ Rw[fi]          # camera -> world: R^T (X - t)
        Cw = -Rw[fi].T @ tw[fi]
        fusion.add(Pw, lr[v, u][:, ::-1].astype(np.float64), Cw)
        if n % val_every == 0:
            up_cam = Rw[fi] @ up
            r = measure_frame_ortho(xyz, okm, lr, K, expected,
                                    mm_per_px=1.0 if expected < 150 else 2.0,
                                    up_cam=up_cam, max_wall_normal_y=0.2, angle_range_deg=4)
            if r:
                r.update(frame=p.name)
                siding_results.append(r)
        if n % 50 == 0:
            print(f"  fused {n}/{len(good_frames)}", flush=True)

    # 9. export ---------------------------------------------------------------------
    print("building point cloud and mesh...", flush=True)
    pts, rgb, view, nseen = fusion.result(min_frames=args.min_views)
    print(f"  fused voxels seen in >= {args.min_views} frames: {len(pts)}")
    up2, ginfo = sc.refine_up_with_ground(pts, up)
    print(f"  gravity: ground plane {ginfo}")
    if ginfo.get("ground_found"):
        up = up2
        Rup = sc.align_up_rotation(up)
    log["gravity"] = ginfo
    ex = export_cloud_and_mesh(pts, rgb, out, name, vox, view_dirs=view, R_world=Rup,
                               make_mesh=not args.no_mesh)
    z0 = ex["z0_mm"]
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(ex["cloud"])
    with (out / f"{name}_camera_poses.csv").open("w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["frame", "left_image", "cx_mm", "cy_mm", "cz_mm", "r00", "r01", "r02",
                      "r10", "r11", "r12", "r20", "r21", "r22"])
        for fi in good_frames:
            C = Rup @ (-Rw[fi].T @ tw[fi])
            C[2] -= z0
            Rc = Rup @ Rw[fi].T  # camera->output world
            wtr.writerow([frames[fi].name, str(frames[fi].left), *np.round(C, 2), *np.round(Rc.ravel(), 6)])

    # 10. validation -----------------------------------------------------------------
    summ = robust_summary(siding_results, expected, min_strength=args.siding_min_strength)
    with (out / f"{name}_siding_validation.csv").open("w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["frame", "period_mm", "period_in", "strength", "courses", "plane_depth_mm"])
        for r in siding_results:
            wtr.writerow([r["frame"], f"{r['period_mm']:.2f}", f"{r['period_mm']/MM_PER_INCH:.3f}",
                          f"{r['strength']:.2f}", f"{r['courses']:.1f}", f"{r['plane_depth_mm']:.0f}"])
    log["siding_validation"] = summ
    ext = np.ptp(np.asarray(pcd.points), axis=0) if len(pcd.points) else np.zeros(3)
    log["bbox_mm"] = ext.tolist()
    rig.doffs = base_doffs
    lines = [f"[{name}] frames connected: {len(ok)}; fused: {len(good_frames)} "
             f"({sorted({frames[f].dataset for f in good_frames})})",
             f"Calibration: {rig.path.name}; rig states (vertical px) {np.round(gcent, 1).tolist()}; "
             f"BA disparity offsets {np.round(doffs, 2).tolist()} px",
             f"BA reprojection error (inliers): median {log['ba_median_err_px']:.3f} px, "
             f"RMS {log['ba_rms_err_px']:.3f} px",
             f"Bounding box (gravity aligned): {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm "
             f"= {ext[0]/MM_PER_INCH:.1f} x {ext[1]/MM_PER_INCH:.1f} x {ext[2]/MM_PER_INCH:.1f} in"]
    if summ.get("n_good"):
        lines.append(f"Siding course height: {summ['median_mm']/MM_PER_INCH:.3f} in measured "
                     f"(median of {summ['n_good']} frames, MAD {summ['mad_mm']/MM_PER_INCH:.3f} in) "
                     f"vs {SLAT_IN[obj]} in tape -> error {summ['error_mm']/MM_PER_INCH:+.3f} in "
                     f"({summ['error_pct']:+.2f}%)")
    else:
        lines.append("Siding course height: not enough confident frames")
    lines.append(f"Files: {Path(ex['cloud']).name}, {Path(ex.get('mesh_stl', '-')).name}")
    log["lines"] = lines
    return log


# ======================================================================================
# LoFTR linking (default since 2026-12-12)
# ======================================================================================
GARAGE_INTERIOR = [("garage1", 195, 10 ** 6)]   # camera went inside the garage from pair ~195


def parse_exclude(obj, spec):
    if spec == "none":
        return []
    if spec == "default":
        return GARAGE_INTERIOR if obj == "garage" else []
    out = []
    for item in spec.split(","):
        ds, rng = item.split(":")
        a, b = rng.split("-")
        out.append((ds, int(a), int(b)))
    return out


def link_all(F, L, cand, obj, args):
    """LoFTR-verify all candidate links. Cached per frame set + linker settings: the cache keeps every
    tested pair, the verified links and the linker's per-frame point lists; only untested pairs run."""
    import hashlib
    import pickle
    from common import CACHE_DIR
    names = [f"{p.dataset}_{p.index}" for p in F.frames]
    key = hashlib.sha1(repr((names, L.conf, L.min_inl, L.tol, L.max_off, L.max_matches)).encode()).hexdigest()[:16]
    path = CACHE_DIR / "loftr_links" / f"{obj}_v2_{key}.pkl"
    edges, tested = [], set()
    if path.exists():
        d = pickle.loads(path.read_bytes())
        L.kp, L.ur, L.key = d["kp"], d["ur"], d["key"]
        tested = set(d["tested"])
        for (i, j, R, t, m, ni, off, dep) in d["edges"]:
            e = sc.Edge(i, j, R, t, m)
            e.n_inliers, e.offset_px, e.depth_mm = ni, off, dep
            edges.append(e)
        print(f"loaded {len(edges)} cached LoFTR links of {len(tested)} tested pairs ({path.name})")
    todo = [c for c in cand if tuple(c) not in tested]
    if todo:
        print(f"testing {len(todo)} candidate links with LoFTR ...", flush=True)
        tl = time.time()
        for n, (a, b) in enumerate(todo):
            e = L.link(a, b)
            tested.add((a, b))
            if e is not None:
                edges.append(e)
            if n % 1000 == 0 and n:
                print(f"  {n}/{len(todo)} tested, {len(edges)} verified ({time.time() - tl:.0f}s)", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"kp": L.kp, "ur": L.ur, "key": L.key, "tested": sorted(tested), "edges": [
            (e.i, e.j, e.R, e.t, e.matches, e.n_inliers, e.offset_px, e.depth_mm) for e in edges]}))
    want = {tuple(c) for c in cand}
    return [e for e in edges if (e.i, e.j) in want]


def solve_frame_offsets(F, edges, ridge=0.3):
    """Disparity offset of every frame (px), relative to its neighbours.

    Each link measures the disparity frame a predicts for frame b minus what b measured; with a
    per-frame error delta (measured = true + delta) that is delta_a - delta_b. Adjacent frames
    3 s apart in the same mount state differ by up to +-5 px (up to 8 % depth at the garage),
    and the differences are consistent around triangles of frames, so they are real per-frame
    rig changes (or left/right capture time offsets while moving), not noise. Robust (Huber IRLS)
    least squares over all links; the small ridge fixes the free level per connected group
    (the absolute level per mount state is then estimated by the bundle adjustment)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl
    n, m = len(F), len(edges)
    if not m:
        return np.zeros(n), {"summary": "no links"}
    ri = np.array([e.i for e in edges])
    rj = np.array([e.j for e in edges])
    o = np.array([e.offset_px for e in edges])
    w0 = np.sqrt(np.array([e.n_inliers for e in edges], float))
    w = w0.copy()
    rows = np.r_[np.arange(m), np.arange(m)]
    for _ in range(10):
        A = sp.vstack([sp.csr_matrix((np.r_[w, -w], (rows, np.r_[ri, rj])), shape=(m, n)),
                       sp.identity(n) * ridge]).tocsr()
        d = sl.lsqr(A, np.r_[w * o, np.zeros(n)], atol=1e-10, btol=1e-10)[0]
        res = o - (d[ri] - d[rj])
        s = 1.4826 * np.median(np.abs(res)) + 1e-6
        w = w0 * np.minimum(1, 1.5 * s / np.maximum(np.abs(res), 1e-9))
    before = np.percentile(np.abs(o), [50, 90])
    after = np.percentile(np.abs(res), [50, 90])
    q = np.percentile(d, [5, 50, 95])
    summ = (f"frame offsets 5/50/95 % = {q[0]:+.2f}/{q[1]:+.2f}/{q[2]:+.2f} px; link disagreement median/90 % "
            f"{before[0]:.2f}/{before[1]:.2f} px -> {after[0]:.2f}/{after[1]:.2f} px")
    return d, {"summary": summ, "pct5_50_95": q.tolist(), "link_disagreement_before": before.tolist(),
               "link_disagreement_after": after.tolist()}


def refine_links(F, L, edges):
    """Re-estimate every link with a two-view stereo BA on the offset-corrected disparities."""
    from loftr_link import refine_two_view
    rig = F.rig
    t0 = time.time()
    for e in edges:
        m = e.matches
        kpa = np.asarray(L.kp[e.i])[m[:, 0]]
        kpb = np.asarray(L.kp[e.j])[m[:, 1]]
        da = kpa[:, 0] - np.asarray(L.ur[e.i])[m[:, 0]]
        db = kpb[:, 0] - np.asarray(L.ur[e.j])[m[:, 1]]
        ok = (da > 1) & (db > 1)
        if ok.sum() < 10:
            continue
        e.R, e.t, e.offset_px, e.rms = refine_two_view(e.R, e.t, kpa[ok], da[ok], kpb[ok], db[ok], rig.f, rig.cx,
                                                       rig.cy, rig.baseline_mm, 0.0)
    print(f"refined {len(edges)} links on corrected disparities ({time.time() - t0:.0f}s)", flush=True)


def geometric_loop_links(F, L, Rw, tw, sub, delta, tested, args):
    """Second-chance loop closures proposed from the adjusted poses.

    Image retrieval misses many revisits (other lap, other distance/light). Once poses exist,
    frames whose cameras stand close together and look the same way - but were taken far apart
    in time - must see the same surfaces. Those pairs are LoFTR-tested; a new link is kept only
    if it agrees with the current poses within a drift tolerance (--geo-deg, --geo-mm/--geo-rel)."""
    fr = sorted(Rw)
    C = np.array([-Rw[f].T @ tw[f] for f in fr])
    V = np.array([Rw[f].T @ np.array([0, 0, 1.0]) for f in fr])
    look = C + V * args.geo_look_mm
    have = {(min(e.i, e.j), max(e.i, e.j)) for e in sub} | set(tested or ())
    idx = np.array([f.index for f in F.frames])
    dsn = np.array([f.dataset for f in F.frames])
    prop = []
    for n, a in enumerate(fr):
        d = np.linalg.norm(C - C[n], axis=1) + np.linalg.norm(look - look[n], axis=1)
        cosv = V @ V[n]
        order = np.argsort(d)
        k = 0
        for m in order:
            b = fr[m]
            if b == a or cosv[m] < np.cos(np.radians(args.geo_view_deg)) or d[m] > args.geo_max_mm:
                continue
            if dsn[a] == dsn[b] and abs(idx[a] - idx[b]) <= args.odo_gap:
                continue
            key = (min(a, b), max(a, b))
            if key in have:
                continue
            have.add(key)
            prop.append(key)
            k += 1
            if k >= args.geo_k:
                break
    if not prop:
        return []
    nb = [len(u) for u in L.ur]
    raw = [e for e in (L.link(a, b) for a, b in prop) if e is not None]
    for f in range(len(F)):                     # new points: apply this frame's disparity correction
        if len(L.ur[f]) > nb[f] and delta is not None:
            L.ur[f][nb[f]:] = [u + delta[f] for u in L.ur[f][nb[f]:]]
    if delta is not None:
        for e in raw:                           # offset relative to the corrected disparities
            e.offset_px -= (delta[e.i] - delta[e.j])
    refine_links(F, L, raw)
    keep = []
    for e in raw:
        Rr = Rw[e.j] @ Rw[e.i].T
        tr_ = tw[e.j] - Rr @ tw[e.i]
        if (_rel_angle_deg(Rr @ e.R.T) < args.geo_deg
                and np.linalg.norm(tr_ - e.t) < max(args.geo_mm, args.geo_rel * e.depth_mm)):
            keep.append(e)
    print(f"  geometric loop proposals: {len(prop)} tested, {len(raw)} verified, {len(keep)} consistent with "
          f"the poses (added)", flush=True)
    return keep


_DEPTH = {}


def _depth_small(F, fi, delta, step=4):
    """Frame fi's dense camera-frame points at 1/step resolution (NaN where invalid)."""
    if fi not in _DEPTH:
        import pipeline_ps as pp
        xyz, ok, _ = pp.frame_points(F, fi, 30000, extra_doffs=float(delta[fi]) if delta is not None else 0.0)
        z = xyz[..., 2].copy()
        z[~ok] = np.nan
        _DEPTH[fi] = (xyz[::step, ::step].astype(np.float32), z[::step, ::step].astype(np.float32))
    return _DEPTH[fi]


def _seg_name(F, c):
    ii = sorted(c)
    return f"{F.frames[ii[0]].dataset} {F.frames[ii[0]].index}-{F.frames[ii[-1]].index}"


def freespace_score(F, segA, segB, fa, fb, RAB, tAB, Rs, ts, delta, args, step=4, nb=4):
    """How well two odometry segments agree when placed by (RAB, tAB) (X_B = RAB X_A + tAB).

    Frames near the join on each side (closure frames +- nb neighbours) are used. Every dense point
    of a B frame is projected into each A frame (and vice versa): it AGREES if it lands on the
    surface the A frame measured there, and VIOLATES if it lies clearly in front of it - inside
    space the A camera saw through, which cannot hold a surface. A wrong placement from look-alike
    siding agrees on the matched wall but violates around it (corners, ground, other buildings)."""
    f, cx, cy = F.rig.f / step, F.rig.cx / step, F.rig.cy / step

    def near(seg, fr):
        ss = sorted(seg)
        pos = {x: n for n, x in enumerate(ss)}
        out = set()
        for x in fr:
            n = pos[x]
            out.update(ss[max(0, n - nb):n + nb + 1])
        return sorted(o for o in out if Rs.get(o) is not None)[:24]

    A, B = near(segA, fa), near(segB, fb)
    # B segment coords -> A segment coords: X_A = RAB^T (X_B - tAB)
    agree = viol = 0
    for src, dst, Rsd, tsd in ((B, A, RAB.T, -RAB.T @ tAB), (A, B, RAB, tAB)):
        for s_ in src:
            P, _ = _depth_small(F, s_, delta, step)
            P = P.reshape(-1, 3)
            P = P[np.isfinite(P[:, 2]) & (P[:, 2] > 0)]
            if len(P) > 4000:
                P = P[:: len(P) // 4000]
            W = (P - ts[s_]) @ Rs[s_]                 # source frame -> source segment coords (R^T (X - t))
            W = W @ Rsd.T + tsd                         # -> destination segment coords
            for d_ in dst:
                Xc = W @ Rs[d_].T + ts[d_]
                z = Xc[:, 2]
                v = z > 300
                u = np.round(f * Xc[v, 0] / z[v] + cx).astype(int)
                w_ = np.round(f * Xc[v, 1] / z[v] + cy).astype(int)
                _, Zd = _depth_small(F, d_, delta, step)
                h, wd = Zd.shape
                inb = (u >= 0) & (u < wd) & (w_ >= 0) & (w_ < h)
                zd = Zd[w_[inb], u[inb]]
                zp = z[v][inb]
                ok = np.isfinite(zd)
                zd, zp = zd[ok], zp[ok]
                tol = np.maximum(100.0, 0.04 * zd)
                agree += int(np.sum(np.abs(zp - zd) < tol))
                viol += int(np.sum(zp < zd - 2.5 * tol))
    n = agree + viol
    return {"agree": agree / max(n, 1), "violation": viol / max(n, 1), "n": n,
            "frames_a": len(A), "frames_b": len(B)}


def _rel_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def select_loop_closures(F, edges, args, feats=None, delta=None):
    """Keep only loop closures that agree with each other (pairwise consistency maximisation).

    Sequential links (same session, within --odo-gap captures) are short-baseline, heavily
    overlapping views and are trusted: they form odometry segments. Every other link (another
    lap / another session) is a loop closure and may be perceptual aliasing - e.g. the garage
    front matched to its look-alike back, or one siding course to the next. Such a wrong link
    folds the whole structure. Each loop closure between segments A and B implies a placement
    of B relative to A (for A == B: the drift-free placement, i.e. identity). Two closures are
    consistent if their placements agree within tolerance; the largest mutually consistent set
    (max clique) is kept per segment pair, and a pair of different segments needs at least
    --pcm-min-support agreeing closures before it is joined.
    """
    import networkx as nx
    idx = np.array([f.index for f in F.frames])
    dsn = np.array([f.dataset for f in F.frames])
    odo = [e for e in edges if dsn[e.i] == dsn[e.j] and abs(idx[e.i] - idx[e.j]) <= args.odo_gap]
    loops = [e for e in edges if not (dsn[e.i] == dsn[e.j] and abs(idx[e.i] - idx[e.j]) <= args.odo_gap)]
    G = nx.Graph()
    G.add_nodes_from(range(len(F)))
    G.add_edges_from((e.i, e.j) for e in odo)
    seg = {}
    segs = [c for c in nx.connected_components(G) if len(c) > 1 or any(c & {e.i, e.j} for e in loops)]
    Rs, ts = {}, {}
    for s, c in enumerate(segs):
        sub = [e for e in odo if e.i in c]
        if sub:
            Rw, tw, _, _ = sc.init_poses(len(F), sub)
            if len(Rw) >= 3 and feats is not None:   # remove chaining drift before comparing placements
                tracks = sc.build_tracks(feats, sub, set(Rw), max_per_frame=args.max_tracks_per_frame)
                for _ in range(2):
                    Rw, tw, _, info = sc.bundle_adjust(Rw, tw, feats, tracks, F.rig, min(Rw), max_nfev=args.ba_iters,
                                                       estimate_doffs=False, verbose=False)
                    bad = info["obs_err"] > args.ba_outlier_px
                    bs = set(zip(info["obs_f"][bad].tolist(), info["obs_p"][bad].tolist()))
                    tracks = [[(f, k) for f, k in tr if (f, p) not in bs] for p, tr in enumerate(tracks)]
                    tracks = [t for t in tracks if len(t) >= 2]
        else:
            Rw, tw = {next(iter(c)): np.eye(3)}, {next(iter(c)): np.zeros(3)}
        for f in c:
            seg[f] = s
            Rs[f], ts[f] = Rw.get(f), tw.get(f)
    # placement of segment B in segment A's frame implied by loop link e (X_b-frame = R X_a-frame + t)
    plac = []
    for e in loops:
        i, j = e.i, e.j
        if Rs.get(i) is None or Rs.get(j) is None:
            continue
        # X_i = Ri X_A + ti ; X_j = R X_i + t ; X_j = Rj X_B + tj  ->  X_B = Rj^T (R (Ri X_A + ti) + t - tj)
        RA = Rs[j].T @ e.R @ Rs[i]
        tA = Rs[j].T @ (e.R @ ts[i] + e.t - ts[j])
        a, b = seg[i], seg[j]
        if a > b:                                      # canonical order: invert
            RA, tA = RA.T, -RA.T @ tA
            a, b = b, a
        # chain length (frames) used: drift grows with it
        plac.append((a, b, RA, tA, e))
    keep = set()
    jlog = []
    cands = []
    by_pair = {}
    for p in plac:
        by_pair.setdefault((p[0], p[1]), []).append(p)
    joined, rejected = 0, 0
    for (a, b), ps in by_pair.items():
        depth = np.median([p[4].depth_mm for p in ps])
        tol_t = max(args.pcm_min_mm, args.pcm_rel * depth)
        if a == b:   # same odometry segment: each closure must agree with the odometry (identity)
            # drift tolerance grows with the number of captures between the two frames
            ok = []
            for p in ps:
                gap = abs(idx[p[4].i] - idx[p[4].j])
                gf = 1 + min(gap / 50.0, 1.0)            # drift allowance, capped at 2x
                tol_g = tol_t * gf
                if _rel_angle_deg(p[2]) < args.pcm_deg * gf and np.linalg.norm(p[3]) < tol_g:
                    ok.append(p)
            keep.update(id(p[4]) for p in ok)
            rejected += len(ps) - len(ok)
            continue
        C = nx.Graph()
        C.add_nodes_from(range(len(ps)))
        for u in range(len(ps)):
            for v in range(u + 1, len(ps)):
                if (_rel_angle_deg(ps[u][2] @ ps[v][2].T) < args.pcm_deg
                        and np.linalg.norm(ps[u][3] - ps[v][3]) < tol_t):
                    C.add_edge(u, v)
        best = max(nx.find_cliques(C), key=len) if len(ps) else []
        if getattr(args, "pcm_debug", False):
            print(f"  pair {a}-{b}: {len(ps)} closures, clique {len(best)}")
            for p in ps:
                print(f"     {p[4].i:4d}-{p[4].j:4d} rot {_rel_angle_deg(p[2]):6.1f} t {np.round(p[3]).astype(int)}")
        # a clique must also span >1 distinct frame on each side to count as independent support
        fi_ = {ps[u][4].i for u in best} | {ps[u][4].j for u in best}
        accept = len(best) >= args.pcm_min_support and len(fi_) >= 3
        if accept and args.freespace_max > 0:
            # free-space test of the implied placement (catches look-alike faces matched to each other)
            pbest = max((ps[u] for u in best), key=lambda p: len(p[4].matches))
            fa = sorted({ps[u][4].i if seg[ps[u][4].i] == a else ps[u][4].j for u in best})
            fb = sorted({ps[u][4].j if seg[ps[u][4].j] == b else ps[u][4].i for u in best})
            sc_ = freespace_score(F, segs[a], segs[b], fa, fb, pbest[2], pbest[3], Rs, ts, delta, args)
            jlog.append({"seg_a": a, "seg_b": b, "n_closures": len(ps), "clique": len(best), **sc_})
            print(f"  join {a}-{b} ({_seg_name(F, segs[a])} + {_seg_name(F, segs[b])}): clique {len(best)}/{len(ps)}, "
                  f"free-space violations {sc_['violation']:.1%} (agree {sc_['agree']:.1%}, n {sc_['n']})", flush=True)
            if sc_["n"] < 500 or sc_["violation"] > args.freespace_max:
                accept = False
        if accept:
            pbest = max((ps[u] for u in best), key=lambda p: len(p[4].matches))
            fa = sorted({ps[u][4].i if seg[ps[u][4].i] == a else ps[u][4].j for u in best})
            viol = jlog[-1]["violation"] if (args.freespace_max > 0 and jlog) else 0.0
            cands.append(dict(a=a, b=b, R=pbest[2], t=pbest[3], fa=fa, edges=[ps[u][4] for u in best],
                              prio=viol - 0.004 * min(len(best), 20),
                              n_all=len(ps)))
        else:
            rejected += len(ps)
    # ---- global consistency of the joins (segment graph). Joins are added strongest-first as a
    # spanning tree (Kruskal); every further join closes a loop of segments and must agree with the
    # placement the tree implies. A disagreeing loop blames every tree join on its path, an agreeing
    # loop credits them; the tree join with the most net blame is banned and the tree rebuilt, until
    # no tree join is blamed more than credited. (A weak wrong join accepted early otherwise makes
    # all the correct joins around it look inconsistent.)
    def loop_dev(c, TR):
        Ra, ta = TR[c["a"]]
        Rb, tb = TR[c["b"]]
        Rp = Rb @ Ra.T
        tp = tb - Rp @ ta                                     # predicted X_B = Rp X_A + tp
        cams = [(-Rs[f_].T @ ts[f_], Rs[f_].T @ np.array([0, 0, 1.0])) for f_ in c["fa"] if Rs.get(f_) is not None]
        pts = np.array([cc + 5000.0 * vv for cc, vv in cams] + [cc for cc, _ in cams])
        dev = np.linalg.norm((pts @ Rp.T + tp) - (pts @ c["R"].T + c["t"]), axis=1).max()
        return _rel_angle_deg(Rp @ c["R"].T), dev

    def kruskal(cl):
        comp = {s_: s_ for s_ in range(len(segs))}
        TR = {s_: (np.eye(3), np.zeros(3)) for s_ in range(len(segs))}     # X_seg = R X_root + t
        members = {s_: {s_} for s_ in range(len(segs))}
        tree, rest = [], []
        Tg = nx.Graph()
        for k, c in enumerate(cl):
            a, b = c["a"], c["b"]
            if comp[a] == comp[b]:
                rest.append(k)
                continue
            ra, rb = comp[a], comp[b]
            Ra, ta = TR[a]
            Rb, tb = TR[b]
            RbA = c["R"] @ Ra
            tbA = c["R"] @ ta + c["t"]                        # X_B = RbA X_rA + tbA
            for m in members[rb]:
                Rm, tm = TR[m]                                # X_m = Rm X_rB + tm, X_rB = Rb^T (X_B - tb)
                TR[m] = (Rm @ Rb.T @ RbA, Rm @ Rb.T @ (tbA - tb) + tm)
                comp[m] = ra
            members[ra] |= members.pop(rb)
            tree.append(k)
            Tg.add_edge(a, b, k=k)
        return comp, TR, tree, rest, Tg

    cl = sorted(cands, key=lambda c: c["prio"])
    banned = set()
    for it in range(60):
        act = [c for n, c in enumerate(cl) if n not in banned]
        idmap = [n for n in range(len(cl)) if n not in banned]
        comp, TR, tree, rest, Tg = kruskal(act)
        score = {}
        bad_loops = []
        for k in rest:
            c = act[k]
            ang, dev = loop_dev(c, TR)
            ok = ang < args.cycle_deg and dev < args.cycle_mm
            c["loop_ok"], c["loop_ang"], c["loop_dev"] = ok, ang, dev
            path = nx.shortest_path(Tg, c["a"], c["b"])
            w = 1.0 if ok else -1.0
            for u, v in zip(path[:-1], path[1:]):
                kk = Tg[u][v]["k"]
                score[kk] = score.get(kk, 0.0) + w
            if not ok:
                bad_loops.append(k)
        if not bad_loops:
            break
        worst = min(score, key=lambda kk: score[kk]) if score else None
        if worst is None or score[worst] >= 0:
            break
        banned.add(idmap[worst])
        c = act[worst]
        print(f"  join {c['a']}-{c['b']} ({_seg_name(F, segs[c['a']])} + {_seg_name(F, segs[c['b']])}) banned: "
              f"net blame {-score[worst]:.0f} from loops of segments", flush=True)
    cyc_rej = len(banned)
    acc_log = []
    for k, c in enumerate(act):
        is_tree = k in set(tree)
        if is_tree or c.get("loop_ok"):
            keep.update(id(e) for e in c["edges"])
            joined += 1
            rejected += c["n_all"] - len(c["edges"])
            acc_log.append((c["a"], c["b"], "tree" if is_tree else "loop", round(c["prio"], 4), len(c["edges"])))
        else:
            cyc_rej += 1
            rejected += c["n_all"]
            print(f"  join {c['a']}-{c['b']} ({_seg_name(F, segs[c['a']])} + {_seg_name(F, segs[c['b']])}) rejected: "
                  f"closes a loop of segments off by {c['loop_ang']:.1f} deg / {c['loop_dev'] / 1000:.2f} m", flush=True)
    rejected += sum(cl[n]["n_all"] for n in banned)
    out = odo + [e for e in loops if id(e) in keep]
    nseg = len(segs)
    summ = (f"{len(odo)} sequential links in {nseg} odometry segments; {len(loops)} loop closures, "
            f"{len(out) - len(odo)} kept (consistent), {rejected} rejected; {joined} segment pairs joined, "
            f"{cyc_rej} joins rejected by the segment-loop check")
    return out, {"summary": summ, "n_odometry_links": len(odo), "n_segments": nseg,
                 "n_loop_closures": len(loops), "n_loop_kept": len(out) - len(odo), "n_loop_rejected": rejected,
                 "segment_sizes": sorted((len(c) for c in segs), reverse=True)[:12], "joins": jlog,
                 "_debug": {"accepted": acc_log, "segs": segs, "TR": TR, "comp": comp, "Rs": Rs, "ts": ts}}


def run_loftr(obj, args):
    import pipeline_ps as pp
    from loftr_link import LoftrLinker
    import networkx as nx
    t0 = time.time()
    out = RUN_DIRS["main"] / obj
    out.mkdir(parents=True, exist_ok=True)
    exclude = parse_exclude(obj, args.exclude)
    F = pp.Frames(obj, max_sync_ms=args.max_sync_ms, blur_rel=args.blur_rel, min_epi=args.min_epi,
                  exclude=exclude, step=args.step)
    print(f"\n=== {obj} (LoFTR linking): {len(F)} usable frames of {F.n_matched} matched pairs; "
          f"rejected {F.rejected}; excluded {len(F.excluded)} frames {exclude}")
    log = {"object": obj, "linker": "loftr", "datasets": OBJECTS[obj], "n_pairs_matched": F.n_matched,
           "n_frames_feature_ok": len(F), "rejected": F.rejected, "excluded": exclude,
           "n_excluded": len(F.excluded)}
    L = LoftrLinker(F, conf=args.loftr_conf, min_inliers=args.loftr_min_inliers, tol_px=args.loftr_tol_px)
    L.preload(range(len(F)))
    cand = sorted(pp.candidate_edges(F, range(len(F)), window=args.window, retrieval_k=args.retrieval_k))
    edges = link_all(F, L, cand, obj, args)
    idx = np.array([f.index for f in F.frames])
    dsn = np.array([f.dataset for f in F.frames])
    far = [e for e in edges if dsn[e.i] != dsn[e.j] or abs(idx[e.i] - idx[e.j]) > 30]
    cross = sum(dsn[e.i] != dsn[e.j] for e in edges)
    print(f"verified links: {len(edges)} (other lap/far in time: {len(far)}, cross-session: {cross})")
    log.update(n_candidates=len(cand), n_edges=len(edges), n_far_edges=len(far), n_cross_session_edges=cross)
    delta = np.zeros(len(F))
    if not args.no_frame_offsets:
        delta, dinfo = solve_frame_offsets(F, edges)
        log["frame_disparity_offsets"] = dinfo
        print(f"per-frame disparity offsets: {dinfo['summary']}", flush=True)
        for f in range(len(F)):                           # corrected disparity d' = d - delta  ->  ur' = ur + delta
            L.ur[f] = [u + delta[f] for u in L.ur[f]]
        refine_links(F, L, edges)
    feats = L.features()
    if not args.no_pcm:
        edges, pinfo = select_loop_closures(F, edges, args, feats, delta)
        pinfo.pop("_debug", None)
        log["loop_closure_selection"] = pinfo
        print(f"loop-closure selection: {pinfo['summary']}", flush=True)
    states = sorted(set(F.state), key=str)
    gid = {fi: states.index(st) for fi, st in enumerate(F.state)}
    G = nx.Graph()
    G.add_edges_from((e.i, e.j) for e in edges)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    log["component_sizes"] = [len(c) for c in comps[:12]]
    print(f"connected groups (frames): {log['component_sizes']}")
    log["parts"] = []
    done = set()
    for c in comps:
        if len(log["parts"]) >= args.max_components or len(c) < args.min_component:
            break
        name = obj if not log["parts"] else f"{obj}_part{len(log['parts']) + 1}"
        print(f"\n--- {name}: {len(c)} frames ({sorted({F.frames[m].dataset for m in c})})")
        part = reconstruct_part_loftr(name, [e for e in edges if e.i in c and e.j in c], c, F, feats, gid,
                                      states, out, args, obj, delta, L, set(cand))
        if part:
            log["parts"].append(part)
    log["runtime_s"] = time.time() - t0
    (out / "report.json").write_text(json.dumps(log, indent=2, default=float))
    lines = [f"Object: {obj}  datasets {OBJECTS[obj]}  linker: LoFTR + RAFT depth",
             f"Matched pairs: {F.n_matched}; usable after blur/consistency: {len(F)} (rejected {F.rejected}); "
             f"excluded {len(F.excluded)} {exclude}",
             f"Verified frame links: {len(edges)} of {len(cand)} tested (other lap / far in time {len(far)}, "
             f"cross-session {cross}); groups {log['component_sizes'][:8]}"]
    for part in log["parts"]:
        lines += ["", *part["lines"]]
    lines.append(f"\nRuntime {log['runtime_s'] / 60:.1f} min")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def reconstruct_part_loftr(name, edges, members, F, feats, gid, states, out, args, obj, delta=None, L=None, tested=None):
    import pipeline_ps as pp
    import networkx as nx
    def solve(sub, feats):
        removed = 0
        for rnd in range(args.loop_rounds + 1):
            Rw, tw, _, _ = sc.init_poses(len(F), sub, weight=lambda e: len(e.matches) + (
                10000 if (F.frames[e.i].dataset == F.frames[e.j].dataset
                          and abs(F.frames[e.i].index - F.frames[e.j].index) <= args.odo_gap) else 0))
            ok = set(Rw)
            fixed = min(ok)
            rpri = None
            if args.structure_priors:
                import structure_prior as sp
                pri = {f: sp.frame_structure(F, f, delta) for f in ok}
                odo_key = lambda e: (F.frames[e.i].dataset == F.frames[e.j].dataset
                                     and abs(F.frames[e.i].index - F.frames[e.j].index) <= args.odo_gap)
                G = sp.world_alignment(Rw, pri)
                Rw = {f: Rw[f] @ G.T for f in Rw}
                Rw = sp.rotation_average(Rw, sub, pri)
                tw = sp.translation_solve(Rw, sub)
                rpri = sp.priors_for_ba(Rw, pri, sigma_up_deg=args.prior_up_deg, sigma_man_deg=args.prior_wall_deg)
                print(f"  structure priors: {len(rpri)} frames with up prior, "
                      f"{sum(v[2] is not None for v in rpri.values())} with wall-direction prior", flush=True)
            if args.pose_graph:
                Rw, tw = sc.pose_graph(Rw, tw, sub, fixed)
            tracks = sc.build_tracks(feats, sub, ok, max_per_frame=args.max_tracks_per_frame)
            groups = {f: gid[f] for f in ok}
            used = sorted(set(groups.values()))
            remap = {g: n for n, g in enumerate(used)}
            groups = {f: remap[g] for f, g in groups.items()}
            doffs = np.zeros(len(used))
            for r2 in range(2):
                if args.no_doffs:
                    Rw, tw, pts, info = sc.bundle_adjust(Rw, tw, feats, tracks, F.rig, fixed, max_nfev=args.ba_iters,
                                                         estimate_doffs=False, groups=groups, verbose=False,
                                                         rot_priors=rpri)
                else:   # offsets per mount state, estimated in an outer loop (see sc.bundle_adjust_offsets)
                    Rw, tw, pts, info = sc.bundle_adjust_offsets(Rw, tw, feats, tracks, F.rig, fixed, groups,
                                                                 doffs0=doffs, max_nfev=args.ba_iters, verbose=False,
                                                                 rot_priors=rpri)
                if rpri is not None:                  # re-gate the priors on the adjusted poses
                    rpri = sp.priors_for_ba(Rw, pri, sigma_up_deg=args.prior_up_deg,
                                            sigma_man_deg=args.prior_wall_deg)
                doffs = info["doffs"]
                print(f"  BA round {rnd + 1}.{r2 + 1}: median {np.median(info['obs_err']):.2f} px, "
                      f"offsets {np.round(doffs, 2).tolist()} px", flush=True)
                bad = info["obs_err"] > args.ba_outlier_px
                badset = set(zip(info["obs_f"][bad].tolist(), info["obs_p"][bad].tolist()))
                tracks = [[(f, k) for f, k in tr if (f, p) not in badset] for p, tr in enumerate(tracks)]
                tracks = [t for t in tracks if len(t) >= 2]
            if rnd == args.loop_rounds:
                break
            # loop consistency: every link must agree with the jointly adjusted poses
            bad_e = []
            Gb = nx.Graph()
            Gb.add_edges_from((e.i, e.j) for e in sub)
            bridges = {frozenset(b) for b in nx.bridges(Gb)}
            for e in sub:
                if e.i not in Rw or e.j not in Rw:
                    continue
                Rr = Rw[e.j] @ Rw[e.i].T
                tr_ = tw[e.j] - Rr @ tw[e.i]
                ang = np.degrees(np.arccos(np.clip((np.trace(Rr @ e.R.T) - 1) / 2, -1, 1)))
                dt = np.linalg.norm(tr_ - e.t)
                k = 2.5 if (F.frames[e.i].dataset == F.frames[e.j].dataset
                            and abs(F.frames[e.i].index - F.frames[e.j].index) <= args.odo_gap) else 1.0
                if frozenset((e.i, e.j)) in bridges:
                    k *= 1.5          # a bridge holds part of the model on: a little more tolerance
                if ang > k * args.loop_max_deg or dt > k * max(args.loop_min_mm, args.loop_rel * e.depth_mm):
                    bad_e.append(e)
            print(f"  loop check {rnd + 1}: {len(bad_e)} of {len(sub)} links disagree with the adjusted poses")
            if not bad_e:
                break
            removed += len(bad_e)
            bs = set(id(e) for e in bad_e)
            sub = [e for e in sub if id(e) not in bs]
            Gr = nx.Graph()
            Gr.add_edges_from((e.i, e.j) for e in sub)
            big = max(nx.connected_components(Gr), key=len)
            sub = [e for e in sub if e.i in big and e.j in big]
        return sub, feats, Rw, tw, info, bad, doffs, groups, remap, used, removed

    sub, feats, Rw, tw, info, bad, doffs, groups, remap, used, removed = solve(list(edges), feats)
    if L is not None and args.geo_loops:
        new = geometric_loop_links(F, L, Rw, tw, sub, delta, tested, args)
        if new:
            feats = L.features()
            sub, feats, Rw, tw, info, bad, doffs, groups, remap, used, rem2 = solve(sub + new, feats)
            removed += rem2
    support = np.bincount(info["obs_f"][~bad], minlength=len(F))
    good = [f for f in sorted(Rw) if support[f] >= args.min_frame_obs]
    if len(good) < args.min_component:
        return None
    ba_med = float(np.median(info["obs_err"][~bad]))
    state_doffs = {f"{states[g][0]}:s{states[g][1]}": float(doffs[remap[g]]) for g in used}
    print(f"  frames kept {len(good)} of {len(Rw)} posed (support filter: >= {args.min_frame_obs} inlier observations; "
          f"support median {np.median(support[sorted(Rw)]):.0f}); BA median {ba_med:.2f} px; links removed by loop check {removed}")
    print(f"  disparity offset per mount state (px): {dict((k, round(v, 2)) for k, v in state_doffs.items())}")
    up = sc.up_vector({f: Rw[f] for f in good})
    vox = args.voxel_mm or DEFAULTS[obj]["voxel"]
    maxd = args.max_depth_mm or DEFAULTS[obj]["max_depth"]
    expected = SLAT_IN[obj] * MM_PER_INCH
    fd = {f: float(doffs[groups[f]]) + (float(delta[f]) if delta is not None else 0.0) for f in good}
    fus, sid = pp.fuse(F, Rw, tw, good, vox, maxd, expected, up=up, doffs=fd,
                       validation_every=max(1, len(good) // args.validation_frames))
    pts, rgb, view, _ = fus.result(min_frames=args.min_views)
    ex = pp.export(out, name, pts, rgb, view, vox, up, F, Rw, tw, good, make_mesh=not args.no_mesh)
    pp.write_siding_csv(out / f"{name}_siding_validation.csv", sid)
    summ, stxt = pp.siding_lines(obj, sid, min_strength=args.siding_min_strength)
    import open3d as o3d
    P = np.asarray(o3d.io.read_point_cloud(ex["cloud"]).points)
    ext = np.ptp(P, axis=0) if len(P) else np.zeros(3)
    dsets = sorted({F.frames[f].dataset for f in good})
    lines = [f"[{name}] frames linked: {len(members)}; fused: {len(good)} ({dsets})",
             f"BA reprojection error (inliers): median {ba_med:.3f} px; links removed by loop check: {removed}",
             f"Disparity offset per mount state (px): " + ", ".join(f"{k} {v:+.2f}" for k, v in state_doffs.items()),
             f"Bounding box (gravity aligned): {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm "
             f"= {ext[0]/MM_PER_INCH:.1f} x {ext[1]/MM_PER_INCH:.1f} x {ext[2]/MM_PER_INCH:.1f} in",
             stxt, f"Files: {Path(ex['cloud']).name}, {Path(ex.get('mesh_stl', '-')).name}"]
    return dict(name=name, n_frames_connected=len(members), n_frames_final=len(good), datasets=dsets,
                ba_median_err_px=ba_med, links_removed_loop_check=removed, disparity_offset_px=state_doffs,
                siding_validation=summ, bbox_mm=ext.tolist(), lines=lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="model", choices=list(OBJECTS) + ["all"])
    ap.add_argument("--stereo", default="raft", choices=["raft", "sgbm"])
    ap.add_argument("--voxel-mm", type=float, default=None)
    ap.add_argument("--max-depth-mm", type=float, default=None)
    ap.add_argument("--min-views", type=int, default=2, help="voxel must be seen in N frames")
    ap.add_argument("--no-mesh", action="store_true", help="only write the point cloud")
    ap.add_argument("--step", type=int, default=1, help="use every Nth frame (speed)")
    ap.add_argument("--max-sync-ms", type=float, default=250.0)
    ap.add_argument("--blur-rel", type=float, default=0.45)
    ap.add_argument("--min-epi", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--retrieval-k", type=int, default=12)
    ap.add_argument("--min-inliers", type=int, default=20)
    ap.add_argument("--max-tracks-per-frame", type=int, default=500)
    ap.add_argument("--ba-iters", type=int, default=50)
    ap.add_argument("--ba-outlier-px", type=float, default=3.0)
    ap.add_argument("--min-frame-obs", type=int, default=25)
    ap.add_argument("--min-component", type=int, default=8, help="min frames for a separate part")
    ap.add_argument("--max-components", type=int, default=4, help="export up to N disconnected parts")
    ap.add_argument("--no-doffs", action="store_true", help="do not estimate disparity offset in BA")
    ap.add_argument("--validation-frames", type=int, default=80)
    ap.add_argument("--siding-min-strength", type=float, default=4.0)
    ap.add_argument("--linker", default="loftr", choices=["loftr", "sift"],
                    help="frame linking: LoFTR + RAFT depth (default) or the original SIFT linking")
    ap.add_argument("--exclude", default="default",
                    help="frame ranges to leave out, e.g. garage1:195-275 ; 'default' = garage interior; 'none'")
    ap.add_argument("--loftr-conf", type=float, default=0.5)
    ap.add_argument("--loftr-min-inliers", type=int, default=30)
    ap.add_argument("--loftr-tol-px", type=float, default=1.0)
    ap.add_argument("--loop-rounds", type=int, default=2, help="loop-consistency rejection rounds")
    ap.add_argument("--loop-max-deg", type=float, default=4.0)
    ap.add_argument("--loop-min-mm", type=float, default=100.0)
    ap.add_argument("--loop-rel", type=float, default=0.05)
    ap.add_argument("--no-frame-offsets", action="store_true", help="no per-frame disparity offsets")
    ap.add_argument("--geo-loops", type=int, default=1, help="propose loop closures from the poses (0/1)")
    ap.add_argument("--geo-k", type=int, default=6)
    ap.add_argument("--geo-max-mm", type=float, default=4000.0)
    ap.add_argument("--geo-look-mm", type=float, default=5000.0)
    ap.add_argument("--geo-view-deg", type=float, default=40.0)
    ap.add_argument("--geo-deg", type=float, default=6.0)
    ap.add_argument("--geo-mm", type=float, default=600.0)
    ap.add_argument("--geo-rel", type=float, default=0.12)
    ap.add_argument("--pose-graph", action="store_true",
                    help="pose-graph initialisation before the BA (tested on the garage: worse, off by default)")
    ap.add_argument("--freespace-max", type=float, default=0.10,
                    help="max share of free-space violations for joining two segments (0 = no test)")
    ap.add_argument("--cycle-deg", type=float, default=8.0, help="segment-loop check: max rotation (deg)")
    ap.add_argument("--cycle-mm", type=float, default=1500.0, help="segment-loop check: max offset at the join")
    ap.add_argument("--structure-priors", type=int, default=1,
                    help="per-frame up + wall-direction priors from the scene (1/0)")
    ap.add_argument("--prior-up-deg", type=float, default=2.0)
    ap.add_argument("--prior-wall-deg", type=float, default=3.0)
    ap.add_argument("--no-pcm", action="store_true", help="skip the loop-closure consistency selection")
    ap.add_argument("--odo-gap", type=int, default=10, help="same-session links within N captures = odometry")
    ap.add_argument("--pcm-deg", type=float, default=3.0)
    ap.add_argument("--pcm-min-mm", type=float, default=200.0)
    ap.add_argument("--pcm-rel", type=float, default=0.05)
    ap.add_argument("--pcm-min-support", type=int, default=3)
    args = ap.parse_args()
    for obj in (OBJECTS if args.object == "all" else [args.object]):
        (run_loftr if args.linker == "loftr" else run)(obj, args)


if __name__ == "__main__":
    main()
