from pathlib import Path

import numpy as np
import xugrid as xu


def make_ugrid_map(
    tmp_path: Path, partitions: int, ghost: bool, times, dx: float
) -> Path | list[Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    nx, ny = 6, 2
    x, y = np.meshgrid(np.arange(nx + 1) * dx, np.arange(ny + 1) * dx)
    lower_left = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)[:-1, :-1].ravel()
    nodes = lower_left[:, None] + [0, 1, nx + 2, nx + 1]
    grid = xu.Ugrid2d(x.ravel(), y.ravel(), -1, nodes, name="mesh2d")
    columns = np.tile(np.arange(nx), ny)
    depths = np.where(columns >= 4, 0, np.arange(1, grid.n_face + 1))
    column_groups = np.array_split(np.arange(nx), partitions)
    owners = np.repeat(np.arange(partitions), [len(group) for group in column_groups])
    files = []
    for partition, owned_columns in enumerate(column_groups):
        margin = int(ghost)
        faces = np.flatnonzero(
            (columns >= owned_columns[0] - margin) & (columns <= owned_columns[-1] + margin)
        )
        part = grid.topology_subset(faces)
        ds = part.to_dataset()
        dim = part.face_dimension
        ds = ds.assign_coords(
            time=np.asarray(times, dtype="datetime64[ns]"),
            mesh2d_face_x=(dim, part.face_x, {"standard_name": "projection_x_coordinate"}),
            mesh2d_face_y=(dim, part.face_y, {"standard_name": "projection_y_coordinate"}),
        )
        ds["mesh2d"].attrs["face_coordinates"] = "mesh2d_face_x mesh2d_face_y"
        domain = owners[columns[faces]]
        values = np.where(domain == partition, depths[faces], 999.0)
        ds["mesh2d_flowelem_domain"] = (dim, domain.astype("int32"))
        ds["mesh2d_flowelem_globalnr"] = (dim, (faces + 1).astype("int32"))
        depth_by_time = np.where(values == 0, 0, values + np.arange(len(times))[:, None])
        ds["mesh2d_waterdepth"] = (("time", dim), depth_by_time)
        ds["mesh2d_waterdepth"].attrs.update(mesh="mesh2d", location="face")
        ds["mesh2d_waterlevel"] = (("time", dim), depth_by_time + 10)
        ds["mesh2d_waterlevel"].attrs.update(mesh="mesh2d", location="face")
        name = "sample_map.nc" if partitions == 1 else f"sample_{partition:04d}_map.nc"
        path = tmp_path / name
        ds.to_netcdf(path)
        files.append(path)
    return files[0] if partitions == 1 else files
