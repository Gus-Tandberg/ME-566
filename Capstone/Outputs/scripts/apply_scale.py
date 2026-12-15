"""Apply a uniform scale correction to a reconstructed cloud / mesh (PLY or STL).

    .venv\\Scripts\\python scripts\\apply_scale.py outputs\\01_main_program\\house\\house_cloud.ply 1.0179
    .venv\\Scripts\\python scripts\\apply_scale.py outputs\\01_main_program\\house\\house_mesh.stl --true-in 8.0 --measured-in 7.859

Writes <name>_scaled.<ext>. Scales about the origin (ground stays at z = 0).
Use when an independent reference (e.g. siding course height, a tape-measured wall) shows a
systematic scale error. Note: after rescaling with a reference, that reference can no
longer be used as an independent accuracy check.
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("factor", type=float, nargs="?")
    ap.add_argument("--true-in", type=float)
    ap.add_argument("--measured-in", type=float)
    a = ap.parse_args()
    s = a.factor if a.factor else a.true_in / a.measured_in
    import open3d as o3d
    p = Path(a.file)
    out = p.with_name(f"{p.stem}_scaled{p.suffix}")
    mesh = o3d.io.read_triangle_mesh(str(p))
    if len(mesh.triangles):
        mesh.scale(s, center=(0, 0, 0))
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        o3d.io.write_triangle_mesh(str(out), mesh)
    else:
        pc = o3d.io.read_point_cloud(str(p))
        pc.scale(s, center=(0, 0, 0))
        o3d.io.write_point_cloud(str(out), pc)
    print(f"scale x{s:.5f} -> {out}")


if __name__ == "__main__":
    main()
