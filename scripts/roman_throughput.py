#!/usr/bin/env python3
"""Compute detector-native Roman WFI geometric throughput with PSFSim.

One output row per requested SCA superpixel, not one row per ray.
Run `python roman_throughput.py --help` for command-line options.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, fields, replace

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import least_squares

LOG = logging.getLogger("roman_throughput")
DEFAULT_CONFIG = Path(__file__).with_name("roman_throughput.yaml")


@dataclass(frozen=True)
class Config:
    FILTER: str = "J"
    IDEAL_GEOM: bool = False
    THROUGHPUT_GHOSTPATH: bool = False
    THROUGHPUT_RAYBUNDLE_WIDTH_MM: float = 2500.0
    THROUGHPUT_PIXEL_SIZE_MM: float = 0.010
    THROUGHPUT_DETECTOR_NPIX: int = 4096
    THROUGHPUT_SUPERPIXEL_NPIX: int = 128
    SELECTED_SCAS: list[int] | None = None
    SUPERPIXEL_STEP: int = 1
    THROUGHPUT_RAYBUNDLE_SIDELENGTH: int = 30
    SOLVER_RAYBUNDLE_SIDELENGTH: int = 8
    SEED_XAN_MIN: float = -0.45
    SEED_XAN_MAX: float = 0.45
    SEED_YAN_MIN: float = -0.45
    SEED_YAN_MAX: float = 0.45
    SEED_GRID_N: int = 9
    FIELD_SOLVER_XTOL: float = 1e-7
    FIELD_SOLVER_FTOL: float = 1e-7
    FIELD_SOLVER_GTOL: float = 1e-7
    FIELD_SOLVER_MAX_NFEV: int = 20
    MAX_ACCEPTABLE_LANDING_ERROR_MM: float = 0.10
    MAX_LOCATIONS: int | None = None
    CHECKPOINT_EVERY: int = 100
    PROGRESS_EVERY: int = 1
    RESUME_FROM_CHECKPOINT: bool = False
    RETRY_FAILED: bool = False
    OVERWRITE: bool = False
    THROUGHPUT_CHECKPOINT_PATH: str = "roman_wfi_geometric_throughput_superpixels_checkpoint.csv"
    THROUGHPUT_OUTPUT_PATH: str = "roman_wfi_geometric_throughput_superpixels.csv"
    SCA_SUMMARY_OUTPUT_PATH: str = "sca_throughput_summary_df_128by128.csv"
    THROUGHPUT_TABLE_PATH: str | None = None

    @property
    def n_superpixels(self):
        return self.THROUGHPUT_DETECTOR_NPIX // self.THROUGHPUT_SUPERPIXEL_NPIX

    @property
    def superpixel_size_mm(self):
        return self.THROUGHPUT_SUPERPIXEL_NPIX * self.THROUGHPUT_PIXEL_SIZE_MM

    @property
    def sca_size_mm(self):
        return self.THROUGHPUT_DETECTOR_NPIX * self.THROUGHPUT_PIXEL_SIZE_MM

    @property
    def scas(self):
        return sorted(self.SELECTED_SCAS) if self.SELECTED_SCAS is not None else list(range(1, 19))

    @property
    def bounds(self):
        return (np.array([self.SEED_XAN_MIN, self.SEED_YAN_MIN]),
                np.array([self.SEED_XAN_MAX, self.SEED_YAN_MAX]))


OUTPUT_FIELDS = (
    "THROUGHPUT_CHECKPOINT_PATH", "THROUGHPUT_OUTPUT_PATH",
    "SCA_SUMMARY_OUTPUT_PATH", "THROUGHPUT_TABLE_PATH",
)
KEY_COLUMNS = ["sca", "superpixel_x", "superpixel_y"]
TARGET_COLUMNS = KEY_COLUMNS + [
    "pixel_x_start_0idx", "pixel_x_stop_0idx", "pixel_y_start_0idx", "pixel_y_stop_0idx",
    "pixel_x_center_0idx", "pixel_y_center_0idx", "dx_from_sca_center_mm",
    "dy_from_sca_center_mm", "target_x_fpa_mm", "target_y_fpa_mm",
]
RESULT_DEFAULTS = dict(
    xan_deg=np.nan, yan_deg=np.nan, solver_success=False, solver_cost=np.nan,
    solver_nfev=np.nan, solver_residual_mm=np.nan, actual_x_fpa_mm=np.nan,
    actual_y_fpa_mm=np.nan, final_landing_error_mm=np.nan, landing_within_tolerance=False,
    n_total_rays=np.nan, n_open_rays=np.nan, throughput=np.nan, throughput_percent=np.nan,
    trace_ok=False, error="",
)
AREA_COLUMNS = ["foreshortening_cosine", "geometric_area_mm2", "geometric_area_m2"]
RESULT_COLUMNS = TARGET_COLUMNS + list(RESULT_DEFAULTS) + AREA_COLUMNS
TABLE_COLUMNS = [
    "sca", "superpixel_x", "superpixel_y", "pixel_x_start_0idx", "pixel_x_stop_0idx",
    "pixel_y_start_0idx", "pixel_y_stop_0idx", "target_x_fpa_mm", "target_y_fpa_mm",
    "actual_x_fpa_mm", "actual_y_fpa_mm", "final_landing_error_mm", "xan_deg", "yan_deg",
    "n_open_rays", "n_total_rays", "throughput_percent", "geometric_area_mm2",
    "geometric_area_m2", "trace_ok",
]
BOOL_COLUMNS = ["solver_success", "landing_within_tolerance", "trace_ok"]


def get_fpa_sca_centers():
    """Return nominal SCA 1--18 centers in local FPA mm (earlier notebook)."""
    xfpa = np.array([
        -22.14, -22.29, -22.44, -66.42, -66.92, -67.42, -110.70, -111.48, -112.64,
         22.14,  22.29,  22.44,  66.42,  66.92,  67.42,  110.70,  111.48,  112.64,
    ])
    yfpa = np.array([
        12.15, -37.03, -82.06, 20.90, -28.28, -73.06, 42.20, -6.98, -51.06,
        12.15, -37.03, -82.06, 20.90, -28.28, -73.06, 42.20, -6.98, -51.06,
    ])
    return xfpa, yfpa


def validate_config(cfg):
    for name in ("IDEAL_GEOM", "THROUGHPUT_GHOSTPATH", "RESUME_FROM_CHECKPOINT", "RETRY_FAILED", "OVERWRITE"):
        if type(getattr(cfg, name)) is not bool:
            raise ValueError(f"{name} must be true or false")
    if not isinstance(cfg.FILTER, str) or not cfg.FILTER.strip():
        raise ValueError("FILTER must be a nonempty string")
    for name in ("THROUGHPUT_DETECTOR_NPIX", "THROUGHPUT_SUPERPIXEL_NPIX", "SUPERPIXEL_STEP",
                 "THROUGHPUT_RAYBUNDLE_SIDELENGTH", "SOLVER_RAYBUNDLE_SIDELENGTH", "SEED_GRID_N",
                 "FIELD_SOLVER_MAX_NFEV", "PROGRESS_EVERY", "CHECKPOINT_EVERY", "MAX_LOCATIONS"):
        val = getattr(cfg, name)
        if name == "MAX_LOCATIONS" and val is None:
            continue
        minimum = 0 if name == "CHECKPOINT_EVERY" else (3 if name == "SEED_GRID_N" else 1)
        if type(val) is not int or val < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if cfg.THROUGHPUT_DETECTOR_NPIX % cfg.THROUGHPUT_SUPERPIXEL_NPIX:
        raise ValueError("THROUGHPUT_DETECTOR_NPIX must be divisible by THROUGHPUT_SUPERPIXEL_NPIX")
    for name in ("THROUGHPUT_PIXEL_SIZE_MM", "THROUGHPUT_RAYBUNDLE_WIDTH_MM",
                 "FIELD_SOLVER_XTOL", "FIELD_SOLVER_FTOL", "FIELD_SOLVER_GTOL",
                 "MAX_ACCEPTABLE_LANDING_ERROR_MM", "SEED_XAN_MIN", "SEED_XAN_MAX",
                 "SEED_YAN_MIN", "SEED_YAN_MAX"):
        val = getattr(cfg, name)
        if type(val) not in (int, float) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite number")
        if not name.startswith("SEED_") and val <= 0:
            raise ValueError(f"{name} must be positive")
    if not np.all(cfg.bounds[0] < cfg.bounds[1]):
        raise ValueError("Seed minimum angles must be less than maximum angles")
    if cfg.SELECTED_SCAS is not None:
        scas = cfg.SELECTED_SCAS
        if (not isinstance(scas, list) or not scas or
                any(type(sca) is not int or not 1 <= sca <= 18 for sca in scas) or
                len(set(scas)) != len(scas)):
            raise ValueError("SELECTED_SCAS must be null or a nonempty list of unique integers 1--18")
    if cfg.RESUME_FROM_CHECKPOINT and cfg.OVERWRITE:
        raise ValueError("Resume and overwrite are mutually exclusive")
    if cfg.RETRY_FAILED and not cfg.RESUME_FROM_CHECKPOINT:
        raise ValueError("RETRY_FAILED requires RESUME_FROM_CHECKPOINT")
    paths = [getattr(cfg, name) for name in OUTPUT_FIELDS if getattr(cfg, name) is not None]
    if len(set(paths + [str(metadata_path(cfg))])) != len(paths) + 1:
        raise ValueError("Output and checkpoint paths must be distinct")


def load_config(path, args):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            values = yaml.safe_load(f)
        if values is None:
            values = {}
        if not isinstance(values, dict):
            raise ValueError("YAML must contain a mapping of configuration keys")
    elif args.config is None:
        LOG.info("No default YAML found; using built-in defaults")
        values = {}
    else:
        raise FileNotFoundError(path)
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown YAML configuration key(s): {sorted(map(str, unknown))}")
    cfg = Config(**values)
    overrides = {name: getattr(args, name) for name in (
        "SELECTED_SCAS", "SUPERPIXEL_STEP", "MAX_LOCATIONS", "RESUME_FROM_CHECKPOINT",
        "RETRY_FAILED", "OVERWRITE") if getattr(args, name) is not None}
    cfg = replace(cfg, **overrides)
    resolved = {}
    for name in OUTPUT_FIELDS:
        val = getattr(cfg, name)
        if val is None and name == "THROUGHPUT_TABLE_PATH":
            continue
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{name} must be a nonempty path string")
        resolved[name] = str((path.parent / Path(val).expanduser()).resolve())
    cfg = replace(cfg, **resolved)
    validate_config(cfg)
    return cfg


def trace_throughput_field_point(xan, yan, raybundle_sidelength, cfg):
    """Trace a field point; centroid uses only open rays with finite FPA xy."""
    # Import lazily so --help and --dry-run work without PSFSim installed.
    from psfsim.romantrace import _RomanRayBundle

    rb = _RomanRayBundle(
        float(xan), float(yan), int(raybundle_sidelength), cfg.FILTER,
        width=cfg.THROUGHPUT_RAYBUNDLE_WIDTH_MM, idealgeom=cfg.IDEAL_GEOM,
        ghostpath=cfg.THROUGHPUT_GHOSTPATH, savexy=True, save_bundle_history=False,
    )
    open_mask = np.asarray(rb.open, dtype=bool).reshape(-1)
    xy = np.asarray(rb.xyFPA, dtype=float).reshape(-1, 2)
    if len(xy) != len(open_mask):
        raise ValueError(f"Ray mask/FPA length mismatch: {len(open_mask)} vs {len(xy)}")
    good = open_mask & np.all(np.isfinite(xy), axis=1)
    n_total = open_mask.size
    n_open = int(np.count_nonzero(open_mask))
    throughput = n_open / n_total if n_total else np.nan
    centroid = np.mean(xy[good], axis=0) if np.any(good) else np.full(2, np.nan)
    return dict(n_total_rays=int(n_total), n_open_rays=n_open, throughput=float(throughput),
                throughput_percent=float(100 * throughput), x_fpa_mm=float(centroid[0]),
                y_fpa_mm=float(centroid[1]))


def _quadratic_xy_features(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.column_stack([np.ones_like(x), x, y, x*x, x*y, y*y])


def build_inverse_field_angle_seed_model(cfg):
    records, errors = [], []
    for yan in np.linspace(cfg.SEED_YAN_MIN, cfg.SEED_YAN_MAX, cfg.SEED_GRID_N):
        for xan in np.linspace(cfg.SEED_XAN_MIN, cfg.SEED_XAN_MAX, cfg.SEED_GRID_N):
            try:
                result = trace_throughput_field_point(xan, yan, cfg.SOLVER_RAYBUNDLE_SIDELENGTH, cfg)
                if np.isfinite([result["x_fpa_mm"], result["y_fpa_mm"]]).all():
                    records.append(dict(xan_deg=xan, yan_deg=yan, x_fpa_mm=result["x_fpa_mm"],
                                        y_fpa_mm=result["y_fpa_mm"]))
            except Exception as exc:
                errors.append(repr(exc))
    if errors:
        LOG.warning("%d seed traces raised exceptions; first: %s", len(errors), errors[0])
    calibration_df = pd.DataFrame(records)
    if len(calibration_df) < 6:
        raise RuntimeError("Too few valid calibration points; check PSFSim and seed-angle bounds")
    A = _quadratic_xy_features(calibration_df.x_fpa_mm, calibration_df.y_fpa_mm)
    coef, _, rank, _ = np.linalg.lstsq(A, calibration_df[["xan_deg", "yan_deg"]].to_numpy(), rcond=None)
    if rank < 6:
        raise RuntimeError("Inverse seed calibration has rank < 6; check seed-angle ranges")
    return dict(coef=coef, calibration_df=calibration_df)


def predict_field_angle_seed(target_x, target_y, model, cfg):
    A = _quadratic_xy_features([target_x], [target_y])
    return np.clip((A @ model["coef"])[0], *cfg.bounds)


def solve_field_angle_for_fpa(target_x, target_y, initial_guess, cfg):
    target = np.array([target_x, target_y], dtype=float)
    n_valid = 0
    last_error = None

    def residual(angle):
        nonlocal n_valid, last_error
        try:
            result = trace_throughput_field_point(*angle, cfg.SOLVER_RAYBUNDLE_SIDELENGTH, cfg)
            centroid = np.array([result["x_fpa_mm"], result["y_fpa_mm"]])
            if np.all(np.isfinite(centroid)):
                n_valid += 1
                return centroid - target
        except Exception as exc:
            last_error = repr(exc)
        return np.array([1e3, 1e3])

    solution = least_squares(
        residual, x0=np.clip(initial_guess, *cfg.bounds), bounds=cfg.bounds,
        xtol=cfg.FIELD_SOLVER_XTOL, ftol=cfg.FIELD_SOLVER_FTOL,
        gtol=cfg.FIELD_SOLVER_GTOL, max_nfev=cfg.FIELD_SOLVER_MAX_NFEV,
    )
    if n_valid == 0:
        LOG.debug("No valid solver centroid at (%s, %s); last error=%s", target_x, target_y, last_error)
    return dict(xan_deg=float(solution.x[0]), yan_deg=float(solution.x[1]),
                solver_success=bool(solution.success and n_valid > 0 and not np.array_equal(solution.fun, [1e3, 1e3])),
                solver_cost=float(solution.cost), solver_nfev=int(solution.nfev),
                solver_residual_mm=float(np.linalg.norm(solution.fun)))


def build_targets(cfg):
    xfpa, yfpa = get_fpa_sca_centers()
    indices = range(0, cfg.n_superpixels, cfg.SUPERPIXEL_STEP)
    n = cfg.THROUGHPUT_SUPERPIXEL_NPIX
    centers = -cfg.sca_size_mm/2 + (np.arange(cfg.n_superpixels) + 0.5)*cfg.superpixel_size_mm
    rows = []
    for sca in cfg.scas:
        for sy in indices:
            for sx in indices:
                px, py = sx*n, sy*n
                dx, dy = float(centers[sx]), float(centers[sy])
                rows.append(dict(sca=sca, superpixel_x=sx, superpixel_y=sy,
                    pixel_x_start_0idx=px, pixel_x_stop_0idx=px+n-1,
                    pixel_y_start_0idx=py, pixel_y_stop_0idx=py+n-1,
                    pixel_x_center_0idx=px+(n-1)/2, pixel_y_center_0idx=py+(n-1)/2,
                    dx_from_sca_center_mm=dx, dy_from_sca_center_mm=dy,
                    target_x_fpa_mm=float(xfpa[sca-1]+dx), target_y_fpa_mm=float(yfpa[sca-1]+dy)))
    return rows[:cfg.MAX_LOCATIONS]


def row_key(row):
    return tuple(int(row[k]) for k in KEY_COLUMNS)


def results_dataframe(rows, cfg):
    df = pd.DataFrame(list(rows), columns=RESULT_COLUMNS)
    # Preserve the original notebook's small-angle radial approximation.
    field_angle_deg = np.hypot(df.xan_deg.astype(float), df.yan_deg.astype(float))
    df["foreshortening_cosine"] = np.cos(np.deg2rad(field_angle_deg))
    df["geometric_area_mm2"] = (df.throughput.astype(float) * cfg.THROUGHPUT_RAYBUNDLE_WIDTH_MM**2
                                * df.foreshortening_cosine)
    df["geometric_area_m2"] = df.geometric_area_mm2 / 1e6
    for name in KEY_COLUMNS + ["pixel_x_start_0idx", "pixel_x_stop_0idx", "pixel_y_start_0idx",
                              "pixel_y_stop_0idx", "solver_nfev", "n_total_rays", "n_open_rays"]:
        df[name] = df[name].astype("Int64")
    return df.sort_values(["sca", "superpixel_y", "superpixel_x"]).reset_index(drop=True)


def atomic_write(path, writer):
    """Write next to destination, then replace atomically on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        writer(Path(temp_name))
        os.replace(temp_name, path)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def write_csv(df, path):
    atomic_write(path, lambda temp: df.to_csv(temp, index=False))


def metadata_path(cfg):
    return Path(cfg.THROUGHPUT_CHECKPOINT_PATH + ".meta.json")


def checkpoint_signature(cfg):
    # Operational controls can change on resume; scientific settings cannot.
    excluded = set(OUTPUT_FIELDS) | {"MAX_LOCATIONS", "CHECKPOINT_EVERY", "PROGRESS_EVERY",
                                    "RESUME_FROM_CHECKPOINT", "RETRY_FAILED", "OVERWRITE"}
    science = {k: v for k, v in asdict(cfg).items() if k not in excluded}
    science["SELECTED_SCAS"] = cfg.scas
    payload = {"schema_version": 1, "science_config": science,
               "sca_centers_mm": [a.tolist() for a in get_fpa_sca_centers()]}
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    return {**payload, "sha256": hashlib.sha256(encoded).hexdigest()}


def prepare_checkpoint(cfg, targets):
    cp, meta = Path(cfg.THROUGHPUT_CHECKPOINT_PATH), metadata_path(cfg)
    signature = checkpoint_signature(cfg)
    target_by_key = {row_key(row): row for row in targets}
    if cfg.RESUME_FROM_CHECKPOINT and cp.exists():
        if not meta.exists():
            raise ValueError("Checkpoint metadata is missing; cannot validate scientific settings. Use a new checkpoint path.")
        old = json.loads(meta.read_text(encoding="utf-8"))
        if old != signature:
            raise ValueError("Checkpoint scientific settings differ from this configuration. Use matching settings or a new checkpoint.")
        df = pd.read_csv(cp, keep_default_na=True, float_precision="round_trip")
        missing = set(RESULT_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Checkpoint missing columns: {sorted(missing)}")
        for col in BOOL_COLUMNS:
            vals = df[col].astype(str).str.lower()
            if not vals.isin(["true", "false"]).all():
                raise ValueError(f"Invalid checkpoint boolean values in {col}")
            df[col] = vals.eq("true")
        df["error"] = df["error"].fillna("")
        if df.duplicated(KEY_COLUMNS).any():
            raise ValueError("Duplicate superpixel keys in checkpoint")
        rows = {}
        for row in df.to_dict("records"):
            key = row_key(row)
            if key not in target_by_key:
                raise ValueError(f"Checkpoint row {key} not in current target grid; do not shrink MAX_LOCATIONS")
            if any(not np.isclose(row[k], v, rtol=0, atol=1e-9) for k, v in target_by_key[key].items()):
                raise ValueError(f"Checkpoint target geometry mismatch at {key}")
            rows[key] = row
        if cfg.RETRY_FAILED:
            rows = {k: r for k, r in rows.items() if r["trace_ok"]}
        LOG.info("Loaded %s checkpoint rows; %s retained", f"{len(df):,}", f"{len(rows):,}")
        return rows
    if cfg.RESUME_FROM_CHECKPOINT and not cp.exists():
        LOG.info("Checkpoint not found; starting a new run")
    existing = [Path(getattr(cfg, name)) for name in OUTPUT_FIELDS if getattr(cfg, name) is not None]
    # A metadata-only file may remain after an interrupt before first checkpoint.
    if not cfg.RESUME_FROM_CHECKPOINT:
        existing.append(meta)
    elif meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != signature:
        raise ValueError("Orphaned checkpoint metadata does not match current settings")
    existing = [p for p in existing if p.exists()]
    if existing and not cfg.OVERWRITE:
        raise FileExistsError("Existing output(s): " + ", ".join(map(str, existing)) + ". Use --resume or --overwrite, or change paths.")
    # Establish an empty checkpoint first for fresh/overwrite runs, so old rows
    # cannot be associated with new metadata. A failed setup fails closed.
    write_csv(results_dataframe([], cfg), cp)
    atomic_write(meta, lambda temp: temp.write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8"))
    return {}


def usable_seed(row, cfg):
    return (row["solver_success"] and np.isfinite([row["xan_deg"], row["yan_deg"], row["solver_residual_mm"]]).all()
            and row["solver_residual_mm"] <= cfg.MAX_ACCEPTABLE_LANDING_ERROR_MM)


def process_target(target, solutions, seed_model, cfg):
    result = {**target, **RESULT_DEFAULTS}
    sca, sx, sy = row_key(target)
    tx, ty = target["target_x_fpa_mm"], target["target_y_fpa_mm"]
    local = solutions[sca]
    left = (sy, sx-cfg.SUPERPIXEL_STEP)
    below = (sy-cfg.SUPERPIXEL_STEP, sx)
    try:
        guess = local.get(left)
        if guess is None:
            guess = local.get(below)
        if guess is None:
            guess = predict_field_angle_seed(tx, ty, seed_model, cfg)
        solved = solve_field_angle_for_fpa(tx, ty, guess, cfg)
        result.update(solved)
        if usable_seed(solved, cfg):
            local[(sy, sx)] = np.array([solved["xan_deg"], solved["yan_deg"]])
        measured = trace_throughput_field_point(solved["xan_deg"], solved["yan_deg"],
                                               cfg.THROUGHPUT_RAYBUNDLE_SIDELENGTH, cfg)
        landing = float(np.hypot(measured["x_fpa_mm"]-tx, measured["y_fpa_mm"]-ty))
        result.update(actual_x_fpa_mm=measured["x_fpa_mm"], actual_y_fpa_mm=measured["y_fpa_mm"],
                      final_landing_error_mm=landing, landing_within_tolerance=bool(landing <= cfg.MAX_ACCEPTABLE_LANDING_ERROR_MM),
                      n_total_rays=measured["n_total_rays"], n_open_rays=measured["n_open_rays"],
                      throughput=measured["throughput"], throughput_percent=measured["throughput_percent"],
                      trace_ok=True)
    except Exception as exc:
        result["error"] = repr(exc)
        LOG.warning("SCA %02d tile (%d, %d) failed: %s", sca, sx, sy, exc)
    return result


def summarize(df):
    # Match the notebook: include trace_ok rows, including out-of-tolerance rows.
    return (df[df.trace_ok.astype(bool)].groupby("sca").agg(
        n_sample_locations=("throughput", "size"),
        mean_throughput_percent=("throughput_percent", "mean"),
        min_throughput_percent=("throughput_percent", "min"),
        max_throughput_percent=("throughput_percent", "max"),
        std_throughput_percent=("throughput_percent", "std"),
        median_landing_error_mm=("final_landing_error_mm", "median"),
        max_landing_error_mm=("final_landing_error_mm", "max"),
    ).reset_index())


def run(cfg, dry_run=False):
    targets = build_targets(cfg)
    n_axis = len(range(0, cfg.n_superpixels, cfg.SUPERPIXEL_STEP))
    LOG.info("Filter: %s | ideal geometry: %s | ghostpath: %s", cfg.FILTER, cfg.IDEAL_GEOM, cfg.THROUGHPUT_GHOSTPATH)
    LOG.info("Detector width: %.2f mm | tile width: %.2f mm", cfg.sca_size_mm, cfg.superpixel_size_mm)
    LOG.info("SCAs: %s | grid: %dx%d sampled tiles/SCA | step: %d", cfg.scas, n_axis, n_axis, cfg.SUPERPIXEL_STEP)
    LOG.info("Requested locations: %s | nominal final rays/location: %s", f"{len(targets):,}", f"{cfg.THROUGHPUT_RAYBUNDLE_SIDELENGTH**2:,}")
    if dry_run:
        LOG.info("Dry run: no ray tracing or output writes")
        return 0
    # Fail early before creating outputs if the expected PSFSim API is absent.
    from psfsim.romantrace import _RomanRayBundle  # noqa: F401
    rows = prepare_checkpoint(cfg, targets)
    pending = [t for t in targets if row_key(t) not in rows]
    solutions = {sca: {} for sca in cfg.scas}
    for row in rows.values():
        if usable_seed(row, cfg):
            sca, sx, sy = row_key(row)
            solutions[sca][(sy, sx)] = np.array([row["xan_deg"], row["yan_deg"]])
    start = time.monotonic()
    try:
        if pending:
            LOG.info("Calibrating inverse model (%d nominal field points)", cfg.SEED_GRID_N**2)
            seed_model = build_inverse_field_angle_seed_model(cfg)
            LOG.info("Valid seed-calibration points: %d", len(seed_model["calibration_df"]))
        for counter, target in enumerate(pending, 1):
            sca, sx, sy = row_key(target)
            rows[(sca, sx, sy)] = process_target(target, solutions, seed_model, cfg)
            if counter % cfg.PROGRESS_EVERY == 0 or counter == 1 or counter == len(pending):
                LOG.info("Tracing %s/%s pending | SCA %02d tile (%02d, %02d) | %.1fs elapsed",
                         f"{counter:,}", f"{len(pending):,}", sca, sx, sy, time.monotonic()-start)
            if cfg.CHECKPOINT_EVERY and counter % cfg.CHECKPOINT_EVERY == 0:
                write_csv(results_dataframe(rows.values(), cfg), cfg.THROUGHPUT_CHECKPOINT_PATH)
    except KeyboardInterrupt:
        write_csv(results_dataframe(rows.values(), cfg), cfg.THROUGHPUT_CHECKPOINT_PATH)
        LOG.warning("Interrupted: %d completed rows saved to %s", len(rows), cfg.THROUGHPUT_CHECKPOINT_PATH)
        return 130
    df = results_dataframe(rows.values(), cfg)
    summary = summarize(df)
    write_csv(df, cfg.THROUGHPUT_CHECKPOINT_PATH)
    write_csv(df, cfg.THROUGHPUT_OUTPUT_PATH)
    write_csv(summary, cfg.SCA_SUMMARY_OUTPUT_PATH)
    if cfg.THROUGHPUT_TABLE_PATH:
        write_csv(df[TABLE_COLUMNS], cfg.THROUGHPUT_TABLE_PATH)
    LOG.info("Completed rows: %s | successful traces: %s | within landing tolerance: %s",
             f"{len(df):,}", f"{df.trace_ok.sum():,}", f"{df.landing_within_tolerance.sum():,}")
    LOG.info("Solver unsuccessful: %d | trace exceptions: %d | elapsed: %.1fs",
             int((~df.solver_success.astype(bool)).sum()), int((~df.trace_ok.astype(bool)).sum()), time.monotonic()-start)
    LOG.info("Full output: %s", cfg.THROUGHPUT_OUTPUT_PATH)
    LOG.info("SCA summary: %s", cfg.SCA_SUMMARY_OUTPUT_PATH)
    if cfg.THROUGHPUT_TABLE_PATH:
        LOG.info("Reduced table: %s", cfg.THROUGHPUT_TABLE_PATH)
    if not summary.empty:
        print("\nPer-SCA summary:\n" + summary.to_string(index=False))
    if not df.trace_ok.any():
        LOG.error("No successful final traces; inspect error column in output")
        return 1
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", "-c", type=Path, help="YAML configuration (default: adjacent roman_throughput.yaml)")
    parser.add_argument("--scas", dest="SELECTED_SCAS", nargs="+", type=int, help="Override selected SCA IDs")
    parser.add_argument("--superpixel-step", dest="SUPERPIXEL_STEP", type=int, help="Override sampling step")
    parser.add_argument("--max-locations", dest="MAX_LOCATIONS", type=int, help="Limit number of target locations")
    parser.add_argument("--resume", dest="RESUME_FROM_CHECKPOINT", action=argparse.BooleanOptionalAction, default=None, help="Resume a matching checkpoint")
    parser.add_argument("--retry-failed", dest="RETRY_FAILED", action=argparse.BooleanOptionalAction, default=None, help="Retry trace_ok=False rows when resuming")
    parser.add_argument("--overwrite", dest="OVERWRITE", action=argparse.BooleanOptionalAction, default=None, help="Allow a fresh run to replace existing outputs")
    parser.add_argument("--dry-run", action="store_true", help="Print target-grid diagnostics without tracing or writing")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging and error traceback")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    try:
        path = (args.config or DEFAULT_CONFIG).expanduser().resolve()
        cfg = load_config(path, args)
        LOG.info("Configuration: %s", path)
        return run(cfg, dry_run=args.dry_run)
    except KeyboardInterrupt:
        LOG.warning("Interrupted before or outside tracing loop")
        return 130
    except Exception as exc:
        LOG.error("%s", exc, exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())
