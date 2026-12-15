"""Alternative pose solver: COLMAP (pycolmap 4) on the main program's LoFTR matches.

Why: the main program's own pose solver (links -> spanning tree -> bundle adjustment) is easily
misled by look-alike siding on a large building (sections pasted onto the wrong face, laps fanned
apart). COLMAP's incremental mapper registers one image at a time against an already triangulated
3D model, re-triangulates, filters and bundle-adjusts continuously, which is the standard robust way
to grow a large reconstruction. GLOMAP (global_mapping) is also available.

Inputs reused from the main program: usable frames (blur/consistency filtered), the LoFTR links
(cached, outputs/cache/loftr_links), per-frame disparity offsets. Every frame's rectified LEFT image
is one COLMAP image (pinhole, the common rectified K, fixed); keypoints = the linker's points;
every verified link = matches + a calibrated two-view geometry (relative pose from the stereo link).
COLMAP is monocular here, so the model is scaled afterwards from stereo: for every registered image
the median of (stereo depth / COLMAP depth) over its triangulated keypoints; the global scale is the
median over images. Then the dense RAFT depth maps are fused in COLMAP's poses (same fusion/export
as the main program).

Usage: python scripts/colmap_sfm.py --object house [--mapper incremental|global]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT_DIR, MM_PER_INCH  # noqa: E402

import pipeline_ps as pp  # noqa: E402
import reconstruct as rc  # noqa: E402
import sfm_core as sc  # noqa: E402
from siding import SLAT_IN  # noqa: E402

RUN_DIR = OUT_DIR / "10_main_colmap"


def build_database(F, L, edges, db_path, stereo=True):
    """COLMAP database from the main program's frames and LoFTR links.
    stereo=True: every frame is a 2-camera rig frame (left image + right image, fixed 177.8 mm
    baseline, rectified pinhole), the right keypoints being the left keypoints shifted by their
    (offset-corrected) RAFT disparity and matched 1:1 to them. COLMAP then triangulates every frame
    from its own stereo pair (metric, metres) instead of needing wide baselines between frames."""
    import pycolmap
    if db_path.exists():
        db_path.unlink()
    db = pycolmap.Database.open(str(db_path))
    rig = F.rig
    h, w = 1088, 1456
    B = rig.baseline_mm / 1000.0

    def mkcam():
        c = pycolmap.Camera.create_from_model_name(1, "PINHOLE", rig.f, w, h)
        c.params = np.array([rig.f, rig.f, rig.cx, rig.cy])
        return db.write_camera(c)

    camL = mkcam()
    camR = mkcam() if stereo else None
    rig_id = None
    if stereo:
        R0 = pycolmap.Rig()
        R0.add_ref_sensor(pycolmap.sensor_t(pycolmap.SensorType.CAMERA, camL))
        R0.add_sensor(pycolmap.sensor_t(pycolmap.SensorType.CAMERA, camR),
                      pycolmap.Rigid3d(pycolmap.Rotation3d(np.eye(3)), np.array([-B, 0.0, 0.0])))
        rig_id = db.write_rig(R0)
    img_id, right_id = {}, {}
    for fi, p in enumerate(F.frames):
        kp = np.asarray(L.kp[fi], np.float32).reshape(-1, 2)
        if len(kp) == 0:
            continue
        iid = db.write_image(pycolmap.Image(name=f"{p.dataset}/{p.left.name}", camera_id=camL))
        db.write_keypoints(iid, kp)
        img_id[fi] = iid
        if stereo:
            ur = np.asarray(L.ur[fi], np.float32)
            kr = np.column_stack([ur, kp[:, 1]]).astype(np.float32)
            rid = db.write_image(pycolmap.Image(name=f"{p.dataset}/{p.left.name}.right", camera_id=camR))
            db.write_keypoints(rid, kr)
            right_id[fi] = rid
            fr = pycolmap.Frame()
            fr.rig_id = rig_id
            fr.add_data_id(pycolmap.data_t(pycolmap.sensor_t(pycolmap.SensorType.CAMERA, camL), iid))
            fr.add_data_id(pycolmap.data_t(pycolmap.sensor_t(pycolmap.SensorType.CAMERA, camR), rid))
            db.write_frame(fr)
            ok = np.nonzero((kp[:, 0] - ur) > 1.0)[0].astype(np.uint32)
            m = np.column_stack([ok, ok])
            db.write_matches(iid, rid, m)
            tvg = pycolmap.TwoViewGeometry()
            tvg.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
            tvg.inlier_matches = m
            tvg.cam2_from_cam1 = pycolmap.Rigid3d(pycolmap.Rotation3d(np.eye(3)), np.array([-1.0, 0.0, 0.0]))
            tvg.E = np.array([[0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
            db.write_two_view_geometry(iid, rid, tvg)
    n = 0
    for e in edges:
        if e.i not in img_id or e.j not in img_id:
            continue
        m = np.asarray(e.matches, np.uint32)
        a, b = img_id[e.i], img_id[e.j]
        if a > b:                                   # COLMAP stores pairs with id1 < id2
            a, b, m = b, a, m[:, ::-1].copy()
            R, t = e.R.T, -e.R.T @ e.t
        else:
            R, t = e.R, e.t
        db.write_matches(a, b, m)
        tvg = pycolmap.TwoViewGeometry()
        tvg.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
        tvg.inlier_matches = m
        tn = t / max(np.linalg.norm(t), 1e-9)
        tvg.cam2_from_cam1 = pycolmap.Rigid3d(pycolmap.Rotation3d(R), tn)
        tx = np.array([[0, -tn[2], tn[1]], [tn[2], 0, -tn[0]], [-tn[1], tn[0], 0]])
        tvg.E = tx @ R
        db.write_two_view_geometry(a, b, tvg)
        n += 1
    db.close()
    return img_id, n


def photo_filter(F, edges, delta, obj, thr, gap):
    """Drop look-alike (siding-aliased) revisit links: warp every dense stereo point of one frame into
    the other with the link pose and require locally normalised appearance to agree (photo_check)."""
    import hashlib
    import pickle
    from photo_check import photo_score
    idx = [f.index for f in F.frames]
    dsn = [f.dataset for f in F.frames]
    cache = OUT_DIR / "cache" / "photo" / f"{obj}.pkl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    sc_ = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    keep, drop, t0 = [], 0, time.time()
    todo = [e for e in edges if dsn[e.i] != dsn[e.j] or abs(idx[e.i] - idx[e.j]) > gap]
    for k, e in enumerate(todo):
        key = (F.frames[e.i].left.name, dsn[e.i], F.frames[e.j].left.name, dsn[e.j],
               hashlib.sha1(np.round(np.r_[e.R.ravel(), e.t / 10], 3).tobytes()).hexdigest()[:10])
        if key not in sc_:
            n1 = photo_score(F, e.i, e.j, e.R, e.t, delta)[0]
            Ri, ti = e.R.T, -e.R.T @ e.t
            n2 = photo_score(F, e.j, e.i, Ri, ti, delta)[0]
            sc_[key] = max(n1, n2)
        e.photo = sc_[key]
        if k % 200 == 199:
            cache.write_bytes(pickle.dumps(sc_))
            print(f"  photo check {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    cache.write_bytes(pickle.dumps(sc_))
    bad = {id(e) for e in todo if e.photo < thr}
    out = [e for e in edges if id(e) not in bad]
    v = np.array([e.photo for e in todo]) if todo else np.zeros(1)
    print(f"photo check: {len(todo)} revisit links, NCC p10/50/90 {np.percentile(v, 10):.2f}/"
          f"{np.percentile(v, 50):.2f}/{np.percentile(v, 90):.2f}; dropped {len(bad)} below {thr}", flush=True)
    return out


def doppel_filter(F, edges, thr, gap):
    """Drop revisit links (> gap captures apart or across datasets) that the Doppelgangers++ classifier
    says show different places that merely look alike (scripts/doppel_check.py)."""
    from doppel_check import score_pairs
    idx = [f.index for f in F.frames]
    dsn = [f.dataset for f in F.frames]
    todo = [e for e in edges if dsn[e.i] != dsn[e.j] or abs(idx[e.i] - idx[e.j]) > gap]
    pr = score_pairs([(F.frames[min(e.i, e.j)].left, F.frames[max(e.i, e.j)].left) for e in todo])
    bad = set()
    for e, p in zip(todo, pr):
        e.dg = float(p)
        if p < thr:
            bad.add(id(e))
    print(f"doppelgangers: {len(todo)} links (gap > {gap}), p10/50/90 {np.percentile(pr, 10):.2f}/"
          f"{np.percentile(pr, 50):.2f}/{np.percentile(pr, 90):.2f}; dropped {len(bad)} below {thr}", flush=True)
    return [e for e in edges if id(e) not in bad]


def stereo_scale(F, L, rec, img_id):
    """Scale COLMAP units -> mm from stereo depth of the triangulated keypoints."""
    inv = {v: k for k, v in img_id.items()}
    fB = F.rig.f * F.rig.baseline_mm
    per = []
    for iid, im in rec.images.items():
        if not im.has_pose or iid not in inv:
            continue
        fi = inv[iid]
        ur = np.asarray(L.ur[fi])
        kp = np.asarray(L.kp[fi])
        rat = []
        for k, p2 in enumerate(im.points2D):
            if not p2.has_point3D():
                continue
            d = kp[k, 0] - ur[k]
            if d < 2:
                continue
            Xc = im.cam_from_world() * rec.points3D[p2.point3D_id].xyz
            if Xc[2] <= 0:
                continue
            rat.append((fB / d) / Xc[2])
        if len(rat) >= 10:
            per.append(np.median(rat))
    return float(np.median(per)), np.array(per)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="house")
    ap.add_argument("--mapper", default="incremental", choices=["incremental", "global"])
    ap.add_argument("--voxel-mm", type=float, default=None)
    ap.add_argument("--max-depth-mm", type=float, default=None)
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--max-models", type=int, default=3)
    ap.add_argument("--mono", action="store_true", help="left images only (scale from stereo afterwards)")
    ap.add_argument("--init-tri-deg", type=float, default=3.0)
    ap.add_argument("--min-tri-deg", type=float, default=0.5)
    ap.add_argument("--photo-min", type=float, default=0.25,
                    help="drop non-sequential links whose dense photometric NCC (best direction) is below this")
    ap.add_argument("--dg-min", type=float, default=0.8,
                    help="drop non-sequential links whose Doppelgangers++ same-place probability is below this "
                         "(-1 = off)")
    ap.add_argument("--dg-gap", type=int, default=2,
                    help="links further apart than this many captures go through the Doppelgangers++ check "
                         "(look-alike corners occur within a few captures too)")
    ap.add_argument("--photo-gap", type=int, default=10, help="links further apart than this many captures are checked")
    a = ap.parse_args()
    t0 = time.time()
    obj = a.object
    out = RUN_DIR / obj / a.mapper
    out.mkdir(parents=True, exist_ok=True)
    work = OUT_DIR / "cache" / "colmap" / f"{obj}_{a.mapper}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    F = pp.Frames(obj, exclude=rc.parse_exclude(obj, "default"))
    from loftr_link import LoftrLinker
    L = LoftrLinker(F)
    L.preload(range(len(F)))
    cand = sorted(pp.candidate_edges(F, range(len(F)), window=6, retrieval_k=12))
    edges = rc.link_all(F, L, cand, obj, None)
    delta, dinfo = rc.solve_frame_offsets(F, edges)
    for f in range(len(F)):
        L.ur[f] = [u + delta[f] for u in L.ur[f]]
    rc.refine_links(F, L, edges)
    print(f"{len(edges)} links; per-frame offsets: {dinfo['summary']}")
    if a.photo_min > -1:
        edges = photo_filter(F, edges, delta, obj, a.photo_min, a.photo_gap)
    if a.dg_min > -1:
        edges = doppel_filter(F, edges, a.dg_min, a.dg_gap)
    import pycolmap
    img_id, npairs = build_database(F, L, edges, work / "database.db", stereo=not a.mono)
    print(f"database: {len(img_id)} images, {npairs} verified pairs", flush=True)
    if a.mapper == "incremental":
        opt = pycolmap.IncrementalPipelineOptions()
        opt.ba_refine_focal_length = False
        opt.ba_refine_principal_point = False
        opt.ba_refine_extra_params = False
        opt.extract_colors = False
        opt.min_model_size = 10
        opt.max_num_models = a.max_models
        opt.ba_refine_sensor_from_rig = False
        # frames 3 s apart seen from metres away: small triangulation angles are normal here
        opt.mapper.init_min_tri_angle = a.init_tri_deg
        opt.mapper.init_min_num_inliers = 50
        opt.mapper.filter_min_tri_angle = a.min_tri_deg
        opt.mapper.ba_local_min_tri_angle = a.min_tri_deg
        opt.triangulation.min_angle = a.min_tri_deg
        opt.triangulation.ignore_two_view_tracks = False
        opt.mapper.abs_pose_min_num_inliers = 15
        opt.mapper.abs_pose_min_inlier_ratio = 0.15
        opt.mapper.max_reg_trials = 6
        recs = pycolmap.incremental_mapping(str(work / "database.db"), str(work), str(work / "sparse"), opt)
    else:
        opt = pycolmap.GlobalPipelineOptions()
        recs = pycolmap.global_mapping(str(work / "database.db"), str(work), str(work / "sparse"), opt)
    sizes = sorted(((k, r.num_reg_images()) for k, r in recs.items()), key=lambda x: -x[1])
    print(f"COLMAP {a.mapper}: models (id, registered images) {sizes}  ({time.time() - t0:.0f}s)", flush=True)
    inv = {v: k for k, v in img_id.items()}
    D = rc.DEFAULTS[obj]
    vox = a.voxel_mm or D["voxel"]
    maxd = a.max_depth_mm or D["max_depth"]
    summary = {"object": obj, "mapper": a.mapper, "n_frames": len(F), "n_links": len(edges),
               "models": sizes, "parts": []}
    for n, (k, nreg) in enumerate(sizes[:a.max_models]):
        rec = recs[k]
        if nreg < 10:
            continue
        s, per = stereo_scale(F, L, rec, img_id)
        if not a.mono:
            print(f"  stereo rig: model is metric; stereo-depth check says {s:.1f} mm/unit (expected 1000)")
            s = 1000.0
        Rw, tw = {}, {}
        for iid, im in rec.images.items():
            if not im.has_pose or iid not in inv:
                continue
            T = im.cam_from_world()
            Rw[inv[iid]] = T.rotation.matrix()
            tw[inv[iid]] = np.asarray(T.translation) * s
        good = sorted(Rw)
        name = obj if n == 0 else f"{obj}_part{n + 1}"
        print(f"--- {name}: {len(good)} frames; scale {s:.2f} mm/unit (per-image spread "
              f"{np.percentile(per, 10) / s - 1:+.1%} .. {np.percentile(per, 90) / s - 1:+.1%})", flush=True)
        up = sc.up_vector({f: Rw[f] for f in good})
        fus, sid = pp.fuse(F, Rw, tw, good, vox, maxd, SLAT_IN[obj] * MM_PER_INCH, up=up,
                           doffs={f: float(delta[f]) for f in good},
                           validation_every=max(1, len(good) // 80))
        pts, rgb, view, _ = fus.result(min_frames=a.min_views)
        ex = pp.export(out, name, pts, rgb, view, vox, up, F, Rw, tw, good, make_mesh=not a.no_mesh)
        pp.write_siding_csv(out / f"{name}_siding_validation.csv", sid)
        summ, stxt = pp.siding_lines(obj, sid, min_strength=4.0)
        print("  " + stxt)
        summary["parts"].append({"name": name, "n_frames": len(good), "scale_mm_per_unit": s,
                                 "siding": summ, "cloud": str(ex["cloud"]),
                                 "datasets": sorted({F.frames[f].dataset for f in good})})
    summary["runtime_s"] = time.time() - t0
    (out / "report.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
