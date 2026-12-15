"""Scaled, cleaned house cloud -> Poisson mesh -> STL.

    .venv\\Scripts\\python scripts\\house_to_stl.py outputs\\10_main_colmap\\house\\refined_far --scale 1.0219

Steps (units mm, z up, ground ~ 0):
 1. uniform scale about the origin (default: siding check of that run, expected / measured),
 2. voxel downsample,
 3. crop to the house: footprint = wall-height slice (1.2-2.2 m) occupancy, closed and hole-filled;
    points inside the footprint are kept, points in a ring around it (eaves) only above --eave-z,
    everything else (yard, trees, neighbours) dropped; level points within --ground-cut of a local
    ground height map (from the yard) are dropped too, so the lawn does not skirt the walls,
 4. statistical + radius outlier removal, then 3-D connected components on a voxel grid: only
    components with >= --min-comp-frac of the largest are kept (floating blobs go),
 5. Poisson reconstruction, trimmed back to the data (distance + density) and cut to the crop,
 6. mesh components smaller than --min-mesh-frac of the largest removed, decimation to --target-tris,
    cleanup, small components removed again, STL (mm).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree


def footprint_masks(P, cell, eave_mm, close_mm=1500.0, band_mm=50.0):
    lo = P[:, :2].min(0) - eave_mm - 4 * cell
    ij = ((P[:, :2] - lo) / cell).astype(int)
    H, W = ij[:, 1].max() + 1 + int(eave_mm / cell) + 4, ij[:, 0].max() + 1 + int(eave_mm / cell) + 4
    wall = np.zeros((H, W), np.int32)
    m = (P[:, 2] > 1200) & (P[:, 2] < 2200)
    np.add.at(wall, (ij[m, 1], ij[m, 0]), 1)
    occ = (wall >= 3).astype(np.uint8)
    # biggest connected wall structure = the house outline (fences etc. are separate pieces)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(occ, np.ones((3, 3), np.uint8)))
    big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    occ = ((lab == big) & (occ > 0)).astype(np.uint8)
    # close gaps (e.g. a sparse garage door), widening the closing until the outline encloses most of
    # its convex hull
    hull = np.zeros_like(occ)
    cv2.fillPoly(hull, [cv2.convexHull(cv2.findNonZero(occ))], 1)
    for cm in (close_mm, 2 * close_mm, 3 * close_mm, 4 * close_mm):
        k = int(cm / cell) | 1
        closed = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        filled = ndimage.binary_fill_holes(closed).astype(np.uint8)
        if filled.sum() >= 0.6 * hull.sum():
            break
    k2 = int(2 * band_mm / cell) | 1
    core = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    k3 = int(2 * eave_mm / cell) | 1
    ring = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k3, k3)))
    return lo, core.astype(bool), ring.astype(bool)


def lookup(mask, lo, cell, XY):
    ij = ((XY - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < mask.shape[1]) & (ij[:, 1] < mask.shape[0])
    out = np.zeros(len(XY), bool)
    out[ok] = mask[ij[ok, 1], ij[ok, 0]]
    return out


def keep_big_components(P, cell, min_frac):
    q = np.floor((P - P.min(0)) / cell).astype(np.int64)
    shape = q.max(0) + 1
    grid = np.zeros(shape, bool)
    grid[q[:, 0], q[:, 1], q[:, 2]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    keep_lab = np.zeros(n + 1, bool)
    keep_lab[1:] = sizes >= min_frac * sizes.max()
    return keep_lab[lab[q[:, 0], q[:, 1], q[:, 2]]], n, int(keep_lab.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="folder with house_cloud.ply")
    ap.add_argument("--scale", type=float, default=None,
                    help="default: expected / measured siding course height from the run's report.json")
    ap.add_argument("--voxel", type=float, default=15.0)
    ap.add_argument("--eave", type=float, default=900.0, help="ring around the footprint kept for eaves (mm)")
    ap.add_argument("--eave-z", type=float, default=1800.0, help="ring points kept only above this height")
    ap.add_argument("--wall-band", type=float, default=50.0, help="band kept at all heights outside the wall line (mm)")
    ap.add_argument("--ground-cut", type=float, default=200.0, help="level points this close above local ground are dropped (mm)")
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--min-comp-frac", type=float, default=0.01)
    ap.add_argument("--min-mesh-frac", type=float, default=0.01)
    ap.add_argument("--target-tris", type=int, default=2_000_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    run = Path(a.run_dir)
    out = Path(a.out) if a.out else run / "stl"
    out.mkdir(parents=True, exist_ok=True)
    if a.scale is None:
        sd = json.load(open(run / "report.json"))["siding"]
        a.scale = sd["expected_mm"] / sd["median_mm"]
    rep = {"source": str(run / "house_cloud.ply"), "scale": a.scale}

    pc = o3d.io.read_point_cloud(str(run / "house_cloud.ply"))
    rep["n_in"] = len(pc.points)
    pc.scale(a.scale, center=(0, 0, 0))
    pc = pc.voxel_down_sample(a.voxel)
    rep["n_voxel"] = len(pc.points)
    print(f"[{time.time()-t0:.0f}s] scaled x{a.scale:.5f}, voxel {a.voxel} mm -> {len(pc.points)} pts", flush=True)

    P = np.asarray(pc.points)
    cell = 50.0
    lo, core, ring = footprint_masks(P, cell, a.eave, band_mm=a.wall_band)
    in_core = lookup(core, lo, cell, P[:, :2])
    in_ring = lookup(ring, lo, cell, P[:, :2])
    keep = in_core | (in_ring & (P[:, 2] > a.eave_z))
    # ground: local height map from level surfaces in the yard (outside the eave ring), extended
    # under the house by nearest neighbour; drop level points within --ground-cut of it
    N = np.asarray(pc.normals)
    level = np.abs(N[:, 2]) > 0.85
    gc = 250.0
    gij = ((P[:, :2] - lo) / gc).astype(int)
    GH, GW = gij[:, 1].max() + 1, gij[:, 0].max() + 1
    yard = level & ~in_ring & (P[:, 2] < 1500)
    gkey = gij[yard, 1] * GW + gij[yard, 0]
    o = np.lexsort((P[yard, 2], gkey))
    gk, gz = gkey[o], P[yard, 2][o]
    uk, first, cnts = np.unique(gk, return_index=True, return_counts=True)
    ground = np.full(GH * GW, np.nan)
    ground[uk] = gz[first + (cnts * 0.2).astype(int)]          # 20th percentile per cell
    ground[uk[cnts < 5]] = np.nan
    ground = ground.reshape(GH, GW)
    idx = ndimage.distance_transform_edt(np.isnan(ground), return_distances=False, return_indices=True)
    ground = ndimage.median_filter(ground[idx[0], idx[1]], size=5)
    gz_at = ground[np.clip(gij[:, 1], 0, GH - 1), np.clip(gij[:, 0], 0, GW - 1)]
    is_ground = level & (P[:, 2] < gz_at + a.ground_cut)
    rep["n_ground_cut"] = int((keep & is_ground).sum())
    keep &= ~is_ground
    pc = pc.select_by_index(np.flatnonzero(keep))
    rep["n_crop"] = len(pc.points)
    rep["footprint_m2"] = float(core.sum() * (cell / 1000) ** 2)
    print(f"[{time.time()-t0:.0f}s] crop to house -> {len(pc.points)} pts (footprint {rep['footprint_m2']:.0f} m2)", flush=True)

    pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pc, _ = pc.remove_radius_outlier(nb_points=8, radius=4 * a.voxel)
    rep["n_outlier"] = len(pc.points)
    k, ncomp, nkept = keep_big_components(np.asarray(pc.points), 4 * a.voxel, a.min_comp_frac)
    pc = pc.select_by_index(np.flatnonzero(k))
    rep.update(n_clean=len(pc.points), point_components=ncomp, point_components_kept=nkept)
    print(f"[{time.time()-t0:.0f}s] outliers -> {rep['n_outlier']}, components {ncomp} -> kept {nkept}: "
          f"{len(pc.points)} pts", flush=True)

    # normals: keep the fused (camera-oriented) ones, re-estimated where missing
    if not pc.has_normals():
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=5 * a.voxel, max_nn=40))
    pc.normalize_normals()
    o3d.io.write_point_cloud(str(out / "house_cloud_clean.ply"), pc)

    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=a.depth, linear_fit=True)
    rep["poisson_tris"] = len(mesh.triangles)
    print(f"[{time.time()-t0:.0f}s] Poisson depth {a.depth}: {len(mesh.triangles)} tris", flush=True)
    dens = np.asarray(dens)
    V = np.asarray(mesh.vertices)
    dist, _ = cKDTree(np.asarray(pc.points)).query(V, k=1, workers=-1)
    vin = lookup(ring, lo, cell, V[:, :2])
    mesh.remove_vertices_by_mask((dist > 3 * a.voxel) | (dens < np.quantile(dens, 0.03)) | ~vin)
    tc, cn, _ = mesh.cluster_connected_triangles()
    tc, cn = np.asarray(tc), np.asarray(cn)
    mesh.remove_triangles_by_mask(cn[tc] < a.min_mesh_frac * cn.max())
    mesh.remove_unreferenced_vertices()
    rep.update(mesh_components=int(len(cn)), mesh_components_kept=int((cn >= a.min_mesh_frac * cn.max()).sum()))
    if a.target_tris and len(mesh.triangles) > a.target_tris:
        mesh = mesh.simplify_quadric_decimation(a.target_tris)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    # decimation / non-manifold repair can split off slivers: drop small pieces again
    tc, cn, _ = mesh.cluster_connected_triangles()
    tc, cn = np.asarray(tc), np.asarray(cn)
    mesh.remove_triangles_by_mask(cn[tc] < a.min_mesh_frac * cn.max())
    mesh.remove_unreferenced_vertices()
    rep["final_components"] = int((cn >= a.min_mesh_frac * cn.max()).sum())
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    rep["mesh_tris"] = len(mesh.triangles)
    o3d.io.write_triangle_mesh(str(out / "house_mesh.ply"), mesh)
    o3d.io.write_triangle_mesh(str(out / "house_mesh.stl"), mesh)
    bb = mesh.get_axis_aligned_bounding_box()
    rep["bbox_mm"] = (bb.get_max_bound() - bb.get_min_bound()).round(0).tolist()
    rep["runtime_s"] = time.time() - t0
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
