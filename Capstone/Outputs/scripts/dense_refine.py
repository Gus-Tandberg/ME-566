"""Dense pose refinement of a finished reconstruction, then re-fusion.

COLMAP places every frame from sparse matched keypoints. Its poses are right to a few centimetres /
a degree or so for most frames, but frames that see a surface from far away or at a grazing angle
can be off by 100-250 mm or several degrees. Fused together those frames give doubled ("ghosted")
walls and tilted gutters, and the multi-view fusion (a point must be seen by >= 2 frames in the
same 8 mm voxel) then deletes whatever the frames disagree on, leaving holes.

This step aligns the frames on their DENSE stereo surfaces (standard multiway registration):
  1. every frame's RAFT stereo cloud (with its per-frame disparity offset), downsampled, normals;
  2. neighbour pairs = frames whose clouds overlap in the current poses;
  3. point-to-plane ICP for every pair (robust Tukey loss), starting from the current poses;
  4. pose-graph optimisation of all frames together (Open3D, Levenberg-Marquardt with line
     process: pair results that disagree with the rest are switched off);
  5. re-fusion + export with the refined poses.

Usage: python scripts/dense_refine.py --object house --poses outputs/10_main_colmap/house/incremental/house_camera_poses.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT_DIR, MM_PER_INCH  # noqa: E402

import pipeline_ps as pp  # noqa: E402
import reconstruct as rc  # noqa: E402
import sfm_core as sc  # noqa: E402
from siding import SLAT_IN  # noqa: E402


def frame_offsets(F, obj):
    """Per-frame disparity offsets exactly as colmap_sfm.py used them (from the cached links)."""
    from loftr_link import LoftrLinker
    L = LoftrLinker.__new__(LoftrLinker)
    L.conf, L.min_inl, L.tol, L.max_off, L.max_matches = 0.5, 30, 1.0, 6.0, 250
    cand = sorted(pp.candidate_edges(F, range(len(F)), window=6, retrieval_k=12))
    edges = rc.link_all(F, L, cand, obj, None)
    delta, _ = rc.solve_frame_offsets(F, edges)
    return delta


def load_poses(path, F):
    name2fi = {f"{f.dataset}_{f.index:06d}": k for k, f in enumerate(F.frames)}
    T = {}
    for r in csv.DictReader(open(path)):
        if r["frame"] not in name2fi:
            continue
        R = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
        C = np.array([float(r[k]) for k in ("cx_mm", "cy_mm", "cz_mm")])
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, C                       # world_from_cam
        T[name2fi[r["frame"]]] = M
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="house")
    ap.add_argument("--poses", required=True, help="camera poses CSV of the reconstruction to refine")
    ap.add_argument("--out", default=None)
    ap.add_argument("--icp-voxel", type=float, default=30.0, help="mm")
    ap.add_argument("--icp-max-depth", type=float, default=7000.0, help="mm; stereo beyond this is too noisy")
    ap.add_argument("--max-neighbours", type=int, default=12)
    ap.add_argument("--min-overlap", type=float, default=0.25)
    ap.add_argument("--voxel-mm", type=float, default=None)
    ap.add_argument("--max-depth-mm", type=float, default=None, help="fusion depth limit (default per object)")
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--support-mm", type=float, default=40.0,
                    help="multi-view check cell (mm): >= min-views frames must see surface in the same cell")
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--anchor-mm", type=float, default=300.0, help="soft prior: how far a frame may move")
    ap.add_argument("--anchor-deg", type=float, default=3.0)
    ap.add_argument("--pair-info-div", type=float, default=1.0, help="down-weight pair alignments")
    ap.add_argument("--reuse-icp", action="store_true", help="reuse cached pairwise ICP results (same poses file)")
    a = ap.parse_args()
    t0 = time.time()
    obj = a.object
    out = Path(a.out) if a.out else Path(a.poses).parent.parent / "refined"
    out.mkdir(parents=True, exist_ok=True)
    F = pp.Frames(obj, exclude=rc.parse_exclude(obj, "default"))
    delta = frame_offsets(F, obj)
    T0 = load_poses(a.poses, F)
    frames = sorted(T0)
    print(f"{len(frames)} posed frames from {a.poses}", flush=True)

    import pickle
    cache = OUT_DIR / "cache" / f"dense_refine_{obj}.pkl"
    if a.reuse_icp and cache.exists() and pickle.loads(cache.read_bytes())["poses"] == str(a.poses):
        c = pickle.loads(cache.read_bytes())
        frames, res = c["frames"], c["res"]
        clouds = {}
        for fi, (Pp, Nn) in c["clouds"].items():
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pp))
            pc.normals = o3d.utility.Vector3dVector(Nn)
            clouds[fi] = pc
        before, after = [np.nan], [np.nan]
        print(f"reused {len(res)} cached ICP pair results", flush=True)
    else:
        # 1. per-frame clouds in camera coordinates
        clouds, coarse = {}, {}
        for n, fi in enumerate(frames):
            xyz, ok, _ = pp.frame_points(F, fi, a.icp_max_depth, extra_doffs=float(delta[fi]))
            P = xyz[ok][::3].astype(np.float64)
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(a.icp_voxel)
            if len(pc.points) < 200:                         # nothing usable within the depth limit
                continue
            pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * a.icp_voxel, max_nn=30))
            pc.orient_normals_towards_camera_location(np.zeros(3))
            clouds[fi] = pc
            Pc = np.asarray(pc.voxel_down_sample(120.0).points)
            coarse[fi] = Pc @ T0[fi][:3, :3].T + T0[fi][:3, 3]   # world, coarse
            if n % 100 == 0:
                print(f"  clouds {n}/{len(frames)} ({time.time() - t0:.0f}s)", flush=True)
        dropped = [fi for fi in frames if fi not in clouds]
        frames = [fi for fi in frames if fi in clouds]
        print(f"{len(frames)} frames with usable dense clouds ({len(dropped)} without; they keep no pose)", flush=True)

        # 2. neighbour pairs by overlap of the coarse world clouds
        trees = {fi: cKDTree(coarse[fi]) for fi in frames}
        C = np.array([T0[fi][:3, 3] for fi in frames])
        ctree = cKDTree(C)
        pairs = set()
        for k, fi in enumerate(frames):
            cand = [frames[j] for j in ctree.query_ball_point(C[k], 8000.0) if frames[j] != fi]
            ov = []
            for fj in cand:
                if len(coarse[fj]) == 0 or len(coarse[fi]) == 0:
                    continue
                d, _ = trees[fi].query(coarse[fj], distance_upper_bound=250.0)
                ov.append((float(np.mean(np.isfinite(d))), fj))
            ov.sort(reverse=True)
            for o, fj in ov[:a.max_neighbours]:
                if o >= a.min_overlap:
                    pairs.add((min(fi, fj), max(fi, fj)))
        pairs = sorted(pairs)
        print(f"{len(pairs)} overlapping pairs ({time.time() - t0:.0f}s)", flush=True)

        # 3. pairwise point-to-plane ICP from the current poses (millimetres)
        node = {fi: k for k, fi in enumerate(frames)}
        idx = [f.index for f in F.frames]
        ds = [f.dataset for f in F.frames]
        before, after, moved, res = [], [], [], []
        for n, (i, j) in enumerate(pairs):
            init = np.linalg.inv(T0[i]) @ T0[j]               # cam_j -> cam_i
            est = o3d.pipelines.registration.TransformationEstimationPointToPlane(
                o3d.pipelines.registration.TukeyLoss(k=60.0))
            ev = o3d.pipelines.registration.evaluate_registration(clouds[j], clouds[i], 60.0, init)
            r1 = o3d.pipelines.registration.registration_icp(clouds[j], clouds[i], 150.0, init, est,
                                                             o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
            r2 = o3d.pipelines.registration.registration_icp(clouds[j], clouds[i], 50.0, r1.transformation, est,
                                                             o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
            if r2.fitness < 0.2:
                continue
            seq = ds[i] == ds[j] and abs(idx[i] - idx[j]) <= 2
            res.append((i, j, np.asarray(r2.transformation).copy(), seq))
            before.append(ev.inlier_rmse if ev.fitness > 0 else np.nan)
            after.append(r2.inlier_rmse)
            dT = np.linalg.inv(init) @ r2.transformation
            moved.append((np.linalg.norm(dT[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))))
            if n % 500 == 0:
                print(f"  icp {n}/{len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
        (OUT_DIR / "cache").mkdir(exist_ok=True)
        cache.write_bytes(pickle.dumps(
            {"poses": str(a.poses), "frames": frames, "T0": T0, "res": res,
             "clouds": {fi: (np.asarray(clouds[fi].points), np.asarray(clouds[fi].normals)) for fi in frames}}))
        mv = np.array(moved)
        print(f"ICP on {len(res)} pairs: rmse within 60 mm before {np.nanmedian(before):.1f} mm -> after "
              f"{np.median(after):.1f} mm; pair correction median {np.median(mv[:, 0]):.0f} mm / {np.median(mv[:, 1]):.2f} deg, "
              f"90 % {np.percentile(mv[:, 0], 90):.0f} mm / {np.percentile(mv[:, 1], 90):.2f} deg", flush=True)

    # 4. global pose-graph optimisation, in METRES (Open3D's pose graph and its line-process
    #    thresholds are designed for metre-scale data; in mm it stops at the first iteration)
    def to_m(T):
        T = np.array(T, float)
        T[:3, 3] /= 1000.0
        return T
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(frames)
    G.add_edges_from((i, j) for i, j, _, _ in res)
    comp = max(nx.connected_components(G), key=len)
    solo = [fi for fi in frames if fi not in comp]
    frames_all = list(frames)
    frames = [fi for fi in frames if fi in comp]
    res = [r for r in res if r[0] in comp and r[1] in comp]
    node = {fi: k for k, fi in enumerate(frames)}
    print(f"pose graph over the largest connected group: {len(frames)} frames ({len(solo)} others keep their pose)",
          flush=True)
    cm = {}
    for fi in frames:
        q = o3d.geometry.PointCloud(clouds[fi])
        q.scale(0.001, center=np.zeros(3))
        cm[fi] = q
    pg = o3d.pipelines.registration.PoseGraph()
    for fi in frames:
        pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(to_m(T0[fi])))
    # Every frame is anchored softly to its COLMAP pose by an edge to a fixed "world" node: the dense
    # pair alignments then correct frames locally (cm, a degree or two) but cannot bend the whole
    # house, which COLMAP already got right (small pairwise errors would add up along chains).
    # The anchors are the "certain" edges (they connect everything); all pair results are
    # "uncertain", so the line process switches off pairs that disagree with the rest.
    world = len(frames)
    pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))
    sr, st = np.radians(a.anchor_deg), a.anchor_mm / 1000.0
    anchor_info = np.diag([1 / sr ** 2] * 3 + [1 / st ** 2] * 3)
    for fi in frames:
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(node[fi], world, to_m(T0[fi]), anchor_info,
                                                                  uncertain=False))
    for i, j, T, seq in res:
        Tm = to_m(T)
        info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(cm[j], cm[i], 0.05, Tm)
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(node[j], node[i], Tm, info / a.pair_info_div,
                                                                  uncertain=True))
    opt = o3d.pipelines.registration.GlobalOptimizationOption(max_correspondence_distance=0.05,
                                                              edge_prune_threshold=0.25,
                                                              preference_loop_closure=1.0, reference_node=world)
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Debug)
    o3d.pipelines.registration.global_optimization(
        pg, o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(), opt)
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Warning)
    kept = len(pg.edges) - len(frames)
    T1 = {fi: T0[fi] for fi in solo}
    for fi in frames:
        M = np.array(pg.nodes[node[fi]].pose, float)
        M[:3, 3] *= 1000.0
        T1[fi] = M
    frames = frames_all
    sh = np.array([np.linalg.norm(T1[fi][:3, 3] - T0[fi][:3, 3]) for fi in frames])
    rt = np.array([np.degrees(np.arccos(np.clip((np.trace(T0[fi][:3, :3].T @ T1[fi][:3, :3]) - 1) / 2, -1, 1)))
                   for fi in frames])
    print(f"pose graph: frame moves median {np.median(sh):.0f} mm / {np.median(rt):.2f} deg, "
          f"90 % {np.percentile(sh, 90):.0f} mm / {np.percentile(rt, 90):.2f} deg, max {sh.max():.0f} mm "
          f"({time.time() - t0:.0f}s); {kept} of {len(res)} pair results kept after pruning", flush=True)

    # 5. re-fuse with refined poses
    Rw = {fi: T1[fi][:3, :3].T for fi in frames}
    tw = {fi: -T1[fi][:3, :3].T @ T1[fi][:3, 3] for fi in frames}
    D = rc.DEFAULTS[obj]
    vox = a.voxel_mm or D["voxel"]
    maxd = a.max_depth_mm or D["max_depth"]
    up = sc.up_vector(Rw)
    fus, sid = pp.fuse(F, Rw, tw, frames, vox, maxd, SLAT_IN[obj] * MM_PER_INCH, up=up,
                       doffs={f: float(delta[f]) for f in frames}, validation_every=max(1, len(frames) // 80),
                       support_mm=a.support_mm)
    pts, rgb, view, _ = fus.result(min_frames=a.min_views)
    ex = pp.export(out, obj, pts, rgb, view, vox, up, F, Rw, tw, frames, make_mesh=not a.no_mesh)
    pp.write_siding_csv(out / f"{obj}_siding_validation.csv", sid)
    summ, stxt = pp.siding_lines(obj, sid, min_strength=4.0)
    print("  " + stxt)
    (out / "report.json").write_text(json.dumps({
        "object": obj, "source_poses": str(a.poses), "n_frames": len(frames), "pairs": len(res), "pairs_kept": kept,
        "icp_rmse_before_mm": float(np.nanmedian(before)), "icp_rmse_after_mm": float(np.median(after)),
        "frame_move_median_mm": float(np.median(sh)), "frame_rot_median_deg": float(np.median(rt)),
        "fusion_max_depth_mm": maxd, "min_views": a.min_views, "support_mm": a.support_mm, "siding": summ, "cloud": str(ex["cloud"]),
        "runtime_s": time.time() - t0}, indent=1, default=float))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
