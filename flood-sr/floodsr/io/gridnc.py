from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np

_TIME_UNITS = "nanoseconds since 1970-01-01T00:00:00"


@dataclass(frozen=True)
class GridSpec:
    x0: float
    y_top: float
    dx: float
    nx: int
    ny: int
    crs: str | None = None

    def __post_init__(self) -> None:
        if self.dx <= 0:
            raise ValueError(f"dx must be positive, got {self.dx}")
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError(f"nx and ny must be positive, got ({self.nx}, {self.ny})")

    def _key(self) -> tuple[float, float, float, int, int, str | None]:
        return (round(float(self.x0), 9), round(float(self.y_top), 9), round(float(self.dx), 9), self.nx, self.ny, self.crs)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GridSpec) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def x_centers(self) -> np.ndarray:
        return self.x0 + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx

    def y_centers(self) -> np.ndarray:
        return self.y_top - (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dx

    def refine(self, scale: int) -> "GridSpec":
        if scale < 1 or not isinstance(scale, int):
            raise ValueError(f"scale must be an integer >= 1, got {scale}")
        return GridSpec(
            x0=self.x0,
            y_top=self.y_top,
            dx=self.dx / scale,
            nx=self.nx * scale,
            ny=self.ny * scale,
            crs=self.crs,
        )

    def coarsen(self, scale: int) -> "GridSpec":
        if scale < 1 or not isinstance(scale, int):
            raise ValueError(f"scale must be an integer >= 1, got {scale}")
        if self.nx % scale != 0 or self.ny % scale != 0:
            raise ValueError(f"grid ({self.nx}, {self.ny}) not divisible by scale {scale}")
        return GridSpec(
            x0=self.x0,
            y_top=self.y_top,
            dx=self.dx * scale,
            nx=self.nx // scale,
            ny=self.ny // scale,
            crs=self.crs,
        )

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            self.x0,
            self.y_top - self.ny * self.dx,
            self.x0 + self.nx * self.dx,
            self.y_top,
        )


def _encode_attr(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return json.dumps(value)
    if isinstance(value, bool):
        return int(value)
    return value


class GridNcWriter:
    def __init__(
        self,
        path: str | Path,
        spec: GridSpec,
        variables: list[str],
        times: np.ndarray,
        attrs: dict[str, Any] | None = None,
        chunk: int = 256,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._spec = spec
        self._variables = list(variables)
        times_ns = np.asarray(times, dtype="datetime64[ns]")

        self._ds: netCDF4.Dataset | None = netCDF4.Dataset(self.path, "w", format="NETCDF4")
        self._ds.createDimension("time", len(times_ns))
        self._ds.createDimension("y", spec.ny)
        self._ds.createDimension("x", spec.nx)

        t_var = self._ds.createVariable("time", "i8", ("time",))
        t_var.units = _TIME_UNITS
        t_var.calendar = "proleptic_gregorian"
        t_var[:] = times_ns.astype(np.int64)

        x_var = self._ds.createVariable("x", "f8", ("x",))
        x_var[:] = spec.x_centers()

        y_var = self._ds.createVariable("y", "f8", ("y",))
        y_var[:] = spec.y_centers()

        chunksizes = (1, min(chunk, spec.ny), min(chunk, spec.nx))
        for name in self._variables:
            self._ds.createVariable(
                name,
                "f4",
                ("time", "y", "x"),
                zlib=True,
                complevel=4,
                chunksizes=chunksizes,
                fill_value=np.float32(np.nan),
            )

        for key, value in (attrs or {}).items():
            if value is not None:
                self._ds.setncattr(key, _encode_attr(value))
        self._ds.setncattr("dx", float(spec.dx))
        self._ds.setncattr("dy", float(spec.dx))
        self._ds.setncattr("x0", float(spec.x0))
        self._ds.setncattr("y_top", float(spec.y_top))
        if spec.crs is not None:
            self._ds.setncattr("crs", str(spec.crs))

    def write(self, t_index: int, values: dict[str, np.ndarray]) -> None:
        if self._ds is None:
            raise RuntimeError("writer is closed")
        expected_shape = (self._spec.ny, self._spec.nx)
        for name in self._variables:
            arr = np.asarray(values[name], dtype=np.float32)
            if arr.shape != expected_shape:
                raise ValueError(f"variable '{name}' shape {arr.shape} != expected {expected_shape}")
            self._ds.variables[name][t_index, :, :] = arr

    def close(self) -> None:
        if self._ds is not None:
            self._ds.close()
            self._ds = None

    def __enter__(self) -> "GridNcWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _spec_from_coords(x: np.ndarray, y: np.ndarray, attrs: dict[str, Any]) -> GridSpec:
    nx, ny = len(x), len(y)
    dx_x: float | None = None
    dx_y: float | None = None
    if nx > 1:
        steps = np.diff(x)
        if np.any(steps <= 0):
            raise ValueError("x coordinates must be strictly ascending")
        dx_x = float(steps[0])
        if not np.allclose(steps, dx_x, rtol=1e-6, atol=0.0):
            raise ValueError("x coordinate spacing is not uniform")
    if ny > 1:
        steps = np.diff(y)
        if np.any(steps >= 0):
            raise ValueError("grid must be north-up (y descending)")
        dx_y = float(-steps[0])
        if not np.allclose(-steps, dx_y, rtol=1e-6, atol=0.0):
            raise ValueError("y coordinate spacing is not uniform")
    if dx_x is not None and dx_y is not None:
        if not np.isclose(dx_x, dx_y, rtol=1e-6, atol=0.0):
            raise ValueError(f"x spacing ({dx_x}) and y spacing ({dx_y}) must be equal")
        dx = dx_x
    elif dx_x is not None:
        dx = dx_x
    elif dx_y is not None:
        dx = dx_y
    elif "dx" in attrs:
        dx = float(attrs["dx"])
    else:
        raise ValueError("cannot infer spacing from 1x1 grid without dx attr")
    if "dx" in attrs and np.isclose(float(attrs["dx"]), dx, rtol=1e-6, atol=0.0):
        dx = float(attrs["dx"])
    crs_raw = attrs.get("crs")
    crs = str(crs_raw) if crs_raw not in (None, "") else None
    return GridSpec(x0=float(x[0]) - 0.5 * dx, y_top=float(y[0]) + 0.5 * dx, dx=dx, nx=nx, ny=ny, crs=crs)


def _decode_times(raw_times: np.ndarray, units: str, calendar: str) -> np.ndarray:
    if len(raw_times) == 0:
        return np.array([], dtype="datetime64[ns]")
    if units.lower().startswith("nanoseconds since "):
        ref = np.datetime64(units.split(" since ", 1)[1].strip(), "ns")
        return ref + np.asarray(raw_times, dtype=np.int64).astype("timedelta64[ns]")
    dates = netCDF4.num2date(
        raw_times,
        units=units,
        calendar=calendar,
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )
    return np.asarray(dates, dtype="datetime64[ns]")


class GridNcReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._ds: netCDF4.Dataset | None = None
        self._pid: int | None = None

        with netCDF4.Dataset(self.path, "r") as ds:
            ds.set_auto_mask(False)
            self.attrs: dict[str, Any] = {k: ds.getncattr(k) for k in ds.ncattrs()}
            x = np.asarray(ds.variables["x"][:], dtype=np.float64)
            y = np.asarray(ds.variables["y"][:], dtype=np.float64)
            self.spec = _spec_from_coords(x, y, self.attrs)

            t_var = ds.variables["time"]
            self.times = _decode_times(
                np.asarray(t_var[:]),
                getattr(t_var, "units", ""),
                getattr(t_var, "calendar", "standard"),
            )
            self.variables: list[str] = [
                name for name, var in ds.variables.items() if var.dimensions == ("time", "y", "x")
            ]

    def _open_handle(self) -> netCDF4.Dataset:
        pid = os.getpid()
        if self._ds is None or self._pid != pid:
            # Drop inherited parent handle without closing after fork
            self._ds = netCDF4.Dataset(self.path, "r")
            self._ds.set_auto_mask(False)
            self._pid = pid
        return self._ds

    def read(
        self,
        t_index: int,
        ys: slice = slice(None),
        xs: slice = slice(None),
        variables: list[str] | None = None,
    ) -> np.ndarray:
        ds = self._open_handle()
        names = self.variables if variables is None else variables
        arrays = [np.asarray(ds.variables[name][t_index, ys, xs], dtype=np.float32) for name in names]
        return np.stack(arrays, axis=0)

    def close(self) -> None:
        if self._ds is not None and self._pid == os.getpid():
            self._ds.close()
        self._ds = None
        self._pid = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_ds"] = None
        state["_pid"] = None
        return state

    def __enter__(self) -> "GridNcReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
