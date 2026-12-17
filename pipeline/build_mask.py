"""Build 3-Tier Spatial Tier Mask (data/generated/tier_mask.bin, FWMK v3):
  - Tier 1 (code 2 — Tier 1A: Populated & Visited Earth):
      Land (+ ~4 km coastal buffer) within 30 km of mapped settlements (pop >= 5,000)
      OR inside Natural Earth 50m Urban Areas (+ ~4 km suburban belt), excl. Antarctica.
      (~1.134T cells -> receives the elite Top 3-Bit Neural + Imagery 4-Template phrases!)
  - Tier 2 (code 1 — Tier 1B: Rural & Outer Habited <= 75 km):
      Remaining land (+ ~4 km coastal buffer) within 75 km of settlements (pop >= 5,000).
      (~2.553T cells -> receives clean concrete 4-Template phrases!)
  - Tier 3 (code 0 — Tier 2: Wilderness & Oceans):
      Open Oceans + Antarctica + Greenland interior + Sahara + deep Amazon + central Outback + far Siberia.
      (~28.245T cells -> receives the exact disjoint complement across all 4 templates!)

Binary format (little-endian, version 3):
  - Header (24 bytes):
      magic:       4 bytes  b"FWMK"
      version:     uint32   3
      tile_size:   uint32   1024
      n_bands:     uint32   4884
      total_runs:  uint32   count of RLE runs across all bands
      num_tiers:   uint32   3
  - Band cumulative tier cell counts BEFORE each band + final totals:
      (n_bands + 1) * 3 * uint64  (117,240 bytes)
      Index [b * 3 + 0] = Tier 1 (Populated & Visited <=30km + Urban)
      Index [b * 3 + 1] = Tier 2 (Rural Habited 30..75km)
      Index [b * 3 + 2] = Tier 3 (Wilderness & Oceans)
  - Band run start offsets:
      (n_bands + 1) * uint32  (19,540 bytes)
  - RLE runs:
      total_runs * uint16
      Top 2 bits = code (2 = Tier 1 Populated, 1 = Tier 2 Rural Habited, 0 = Tier 3 Wilderness/Ocean),
      bottom 14 bits = run_len in [1, 16383] coarse tiles.
"""

from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
OUT = ROOT / "data/generated/tier_mask.bin"

# Exact WGS84 constants matching src/core/grid.js
WGS84_A = 6378137.0
WGS84_B = 6356752.314245
WGS84_E2 = 1.0 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A)
CELL_SIZE_M = 4.0
MERIDIONAL_M = 20003931.46
N_LAT = math.ceil(MERIDIONAL_M / CELL_SIZE_M)  # 5,000,983
DELTA_LAT_DEG = 180.0 / N_LAT
DELTA_LAT_RAD = math.pi / N_LAT

TILE_SIZE = 1024
ZONE_ROWS = 4096  # Constant N_LON per 4,096-row (~16.4 km) zone -> razor-straight square grids
N_BANDS = math.ceil(N_LAT / TILE_SIZE)  # 4,884

# 3-Tier Habited proximity definitions (C1)
POPULATED_RADIUS_KM = 30.0
HABITED_RADIUS_KM = 75.0
HABITED_MIN_POP = 5000
EARTH_RADIUS_KM = 6371.0

# Target capacity ceilings (verified by build_neural_tables.py & src/core/packer.js)
TIER1A_CAPACITY_CEIL = 1_400_000_000_000    # Populated & Visited <=30km + Urban (~1.134T actual)
TIER1B_CAPACITY_CEIL = 2_900_000_000_000    # Rural Habited 30..75km (~2.553T actual)
TIER2_CAPACITY_CEIL = 36_000_000_000_000    # Wilderness & Oceans (~28.245T actual)

CODE_WILDERNESS = 0   # Tier 3
CODE_RURAL_HAB = 1    # Tier 2
CODE_POPULATED = 2    # Tier 1


def compute_n_lon_array() -> np.ndarray:
    n_lon = np.empty(N_LAT, dtype=np.int64)
    for z0 in range(0, N_LAT, ZONE_ROWS):
        z1 = min(N_LAT, z0 + ZONE_ROWS)
        phi = -math.pi / 2.0 + ((z0 + z1) * 0.5) * DELTA_LAT_RAD
        sin_phi = math.sin(phi)
        cos_phi = math.cos(phi)
        nu = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_phi * sin_phi)
        circ = 2.0 * math.pi * nu * cos_phi
        cols = max(1, math.ceil(circ / CELL_SIZE_M))
        n_lon[z0:z1] = cols
    return n_lon


def iter_polygon_rings(geojson_path: Path):
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    for feat in data["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        gtype = geom["type"]
        coords = geom["coordinates"]
        if gtype == "Polygon":
            yield coords[0], coords[1:]
        elif gtype == "MultiPolygon":
            for poly in coords:
                yield poly[0], poly[1:]


def rasterize_polygons_scanline(
    geojson_path: Path,
    band_lats: np.ndarray,
    band_ntiles: np.ndarray,
) -> list[np.ndarray]:
    band_xs: list[list[float]] = [[] for _ in range(N_BANDS)]
    band_step_deg = TILE_SIZE * DELTA_LAT_DEG

    for outer, holes in iter_polygon_rings(geojson_path):
        for ring in [outer, *holes]:
            if len(ring) < 3:
                continue
            for i in range(len(ring) - 1):
                x0, y0 = ring[i][0], ring[i][1]
                x1, y1 = ring[i + 1][0], ring[i + 1][1]
                if y0 == y1:
                    continue
                ymin, ymax = (y0, y1) if y0 < y1 else (y1, y0)
                b_lo = max(0, int(math.floor((ymin + 90.0) / band_step_deg)))
                b_hi = min(N_BANDS - 1, int(math.ceil((ymax + 90.0) / band_step_deg)))
                inv_dy = 1.0 / (y1 - y0)
                dx = x1 - x0
                for b in range(b_lo, b_hi + 1):
                    y = float(band_lats[b])
                    if ymin <= y < ymax:
                        x = x0 + (y - y0) * inv_dy * dx
                        band_xs[b].append(x)

    masks: list[np.ndarray] = []
    for b in range(N_BANDS):
        nt = int(band_ntiles[b])
        row = np.zeros(nt, dtype=np.uint8)
        xs = band_xs[b]
        if len(xs) >= 2:
            xs.sort()
            scale = nt / 360.0
            for j in range(0, len(xs) - 1, 2):
                t0 = max(0, min(nt - 1, int(math.floor((xs[j] + 180.0) * scale))))
                t1 = max(0, min(nt - 1, int(math.floor((xs[j + 1] + 180.0) * scale))))
                if t1 >= t0:
                    row[t0 : t1 + 1] = 1
        masks.append(row)
    return masks


def dilate_1_tile(masks: list[np.ndarray], band_ntiles: np.ndarray) -> list[np.ndarray]:
    horiz: list[np.ndarray] = []
    for b in range(N_BANDS):
        m = masks[b]
        if not m.any():
            horiz.append(m.copy())
            continue
        out = m.copy()
        out[1:] |= m[:-1]
        out[:-1] |= m[1:]
        out[0] |= m[-1]
        out[-1] |= m[0]
        horiz.append(out)

    out_all: list[np.ndarray] = []
    for b in range(N_BANDS):
        nt = int(band_ntiles[b])
        out = horiz[b].copy()
        for nb in (b - 1, b + 1):
            if 0 <= nb < N_BANDS and horiz[nb].any():
                nm = horiz[nb]
                n_nt = len(nm)
                if n_nt == nt:
                    out |= nm
                else:
                    idx = np.clip((np.arange(nt) * n_nt) // nt, 0, n_nt - 1)
                    out |= nm[idx]
        out_all.append(out)
    return out_all


def rasterize_habited_disks(
    places_path: Path,
    band_lats: np.ndarray,
    band_ntiles: np.ndarray,
    radius_km: float = HABITED_RADIUS_KM,
    min_pop: int = HABITED_MIN_POP,
) -> list[np.ndarray]:
    """Stamp exact spherical great-circle disks of radius_km around every town >= min_pop (lat > -60°)."""
    data = json.loads(places_path.read_text(encoding="utf-8"))
    disks = [np.zeros(int(band_ntiles[b]), dtype=np.uint8) for b in range(N_BANDS)]

    ang_rad = radius_km / EARTH_RADIUS_KM
    cos_ang = math.cos(ang_rad)
    dlat_deg = math.degrees(ang_rad)
    band_step_deg = TILE_SIZE * DELTA_LAT_DEG

    used = 0
    for feat in data["features"]:
        props = feat.get("properties") or {}
        pop = props.get("pop_max") or 0
        lon0, lat0 = feat["geometry"]["coordinates"][:2]
        if pop < min_pop or lat0 <= -60.0:
            continue
        used += 1
        lat0_r = math.radians(lat0)
        sin0 = math.sin(lat0_r)
        cos0 = math.cos(lat0_r)

        b_lo = max(0, int(math.floor((lat0 - dlat_deg + 90.0) / band_step_deg)))
        b_hi = min(N_BANDS - 1, int(math.ceil((lat0 + dlat_deg + 90.0) / band_step_deg)))

        for b in range(b_lo, b_hi + 1):
            lat_b = float(band_lats[b])
            if lat_b <= -60.0:
                continue
            lat_r = math.radians(lat_b)
            denom = cos0 * math.cos(lat_r)
            if denom <= 1e-12:
                disks[b][:] = 1
                continue
            cos_dlon = (cos_ang - sin0 * math.sin(lat_r)) / denom
            if cos_dlon > 1.0:
                continue
            nt = int(band_ntiles[b])
            if cos_dlon <= -1.0:
                disks[b][:] = 1
                continue
            dlon_deg = math.degrees(math.acos(cos_dlon))
            lo_lon = lon0 - dlon_deg
            hi_lon = lon0 + dlon_deg
            scale = nt / 360.0

            # Handle antimeridian wrap cleanly
            spans = []
            if lo_lon < -180.0:
                spans.append((lo_lon + 360.0, 180.0))
                spans.append((-180.0, hi_lon))
            elif hi_lon > 180.0:
                spans.append((lo_lon, 180.0))
                spans.append((-180.0, hi_lon - 360.0))
            else:
                spans.append((lo_lon, hi_lon))

            for a_lon, b_lon in spans:
                t0 = max(0, min(nt - 1, int(math.floor((a_lon + 180.0) * scale))))
                t1 = max(0, min(nt - 1, int(math.ceil((b_lon + 180.0) * scale))))
                if t1 >= t0:
                    disks[b][t0 : t1 + 1] = 1

    print(f"    Stamped {used:,} settlement disks (pop >= {min_pop:,}, radius = {radius_km:.0f} km)")
    return disks


def encode_band_rle(codes: np.ndarray) -> list[int]:
    n = len(codes)
    if n == 0:
        return []
    change = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    runs: list[int] = []
    for s, e in zip(starts, ends):
        c = int(codes[s])
        rem = int(e - s)
        while rem > 0:
            chunk = min(rem, 16383)
            runs.append((c << 14) | chunk)
            rem -= chunk
    return runs


def main() -> None:
    t0 = time.perf_counter()
    print("1/5 Computing exact WGS84 zoned N_LON(r)...")
    n_lon = compute_n_lon_array()
    total_cells = int(n_lon.sum())
    assert total_cells == 31_932_662_014_442, f"Unexpected total_cells: {total_cells}"

    band_lats = np.empty(N_BANDS, dtype=np.float64)
    band_ntiles = np.empty(N_BANDS, dtype=np.int32)
    for b in range(N_BANDS):
        r0 = b * TILE_SIZE
        r1 = min(N_LAT, r0 + TILE_SIZE)
        band_lats[b] = -90.0 + ((r0 + r1) * 0.5) * DELTA_LAT_DEG
        cols = int(n_lon[r0])
        band_ntiles[b] = (cols + TILE_SIZE - 1) // TILE_SIZE

    print(f"2/6 Rasterizing ne_50m_land.geojson + 1-tile (~4 km) coastal buffer onto {N_BANDS} bands...")
    raw_land = rasterize_polygons_scanline(RAW / "ne_50m_land.geojson", band_lats, band_ntiles)
    land_buffered = dilate_1_tile(raw_land, band_ntiles)

    print("3/6 Rasterizing ne_50m_urban_areas.geojson + 1-tile (~4 km) suburban buffer...")
    raw_urban = rasterize_polygons_scanline(RAW / "ne_50m_urban_areas.geojson", band_lats, band_ntiles)
    urban_buffered = dilate_1_tile(raw_urban, band_ntiles)

    print(f"4/6 Stamping {POPULATED_RADIUS_KM:.0f} km Populated & {HABITED_RADIUS_KM:.0f} km Rural Habited settlement disks...")
    pop_disks = rasterize_habited_disks(
        RAW / "ne_10m_populated_places_simple.geojson", band_lats, band_ntiles,
        radius_km=POPULATED_RADIUS_KM, min_pop=HABITED_MIN_POP,
    )
    hab_disks = rasterize_habited_disks(
        RAW / "ne_10m_populated_places_simple.geojson", band_lats, band_ntiles,
        radius_km=HABITED_RADIUS_KM, min_pop=HABITED_MIN_POP,
    )

    print("5/6 Encoding RLE (FWMK v3) and computing exact per-band 3-tier cell counts...")
    cum_counts = np.zeros((N_BANDS + 1, 3), dtype=np.uint64)
    run_offsets = np.zeros(N_BANDS + 1, dtype=np.uint32)
    all_runs: list[int] = []

    for b in range(N_BANDS):
        r0 = b * TILE_SIZE
        r1 = min(N_LAT, r0 + TILE_SIZE)
        nrows = r1 - r0
        cols = int(n_lon[r0])

        is_t1a = (land_buffered[b] & (pop_disks[b] | urban_buffered[b])).astype(np.uint8)
        is_hab = (land_buffered[b] & (hab_disks[b] | is_t1a)).astype(np.uint8)
        is_t1b = (is_hab & (1 - is_t1a)).astype(np.uint8)
        codes = (is_t1a * CODE_POPULATED + is_t1b * CODE_RURAL_HAB).astype(np.uint8)

        band_runs = encode_band_rle(codes)
        run_offsets[b] = len(all_runs)
        all_runs.extend(band_runs)

        full_tiles = cols // TILE_SIZE
        rem_cells = cols % TILE_SIZE

        t1a_per_row = int((codes[:full_tiles] == CODE_POPULATED).sum()) * TILE_SIZE
        t1b_per_row = int((codes[:full_tiles] == CODE_RURAL_HAB).sum()) * TILE_SIZE
        if rem_cells > 0:
            last_code = int(codes[full_tiles])
            if last_code == CODE_POPULATED:
                t1a_per_row += rem_cells
            elif last_code == CODE_RURAL_HAB:
                t1b_per_row += rem_cells
        t2_per_row = cols - t1a_per_row - t1b_per_row

        cum_counts[b + 1, 0] = cum_counts[b, 0] + np.uint64(t1a_per_row * nrows)
        cum_counts[b + 1, 1] = cum_counts[b, 1] + np.uint64(t1b_per_row * nrows)
        cum_counts[b + 1, 2] = cum_counts[b, 2] + np.uint64(t2_per_row * nrows)

    run_offsets[N_BANDS] = len(all_runs)

    t1a_total = int(cum_counts[N_BANDS, 0])
    t1b_total = int(cum_counts[N_BANDS, 1])
    t2_total = int(cum_counts[N_BANDS, 2])
    assert t1a_total + t1b_total + t2_total == total_cells, "3-tier totals do not sum to Earth cells!"

    print(f"6/6 Writing {OUT} (FWMK v3)...")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIIIII", b"FWMK", 3, TILE_SIZE, N_BANDS, len(all_runs), 3)
    runs_arr = np.array(all_runs, dtype="<u2")
    with open(OUT, "wb") as fh:
        fh.write(header)
        fh.write(cum_counts.astype("<u8").tobytes())
        fh.write(run_offsets.astype("<u4").tobytes())
        fh.write(runs_arr.tobytes())

    elapsed = time.perf_counter() - t0
    size_kb = OUT.stat().st_size / 1024.0
    print(f"\nDone in {elapsed:.2f}s — {OUT.name}: {size_kb:.1f} KB ({len(all_runs):,} RLE runs)")
    print(f"  Tier 1 (Populated <=30km + Urban): {t1a_total:>18,} cells ({t1a_total / 1e12:.4f}T)")
    print(f"  Tier 2 (Rural Habited 30..75km)  : {t1b_total:>18,} cells ({t1b_total / 1e12:.4f}T)")
    print(f"  Tier 3 (Wilderness & Oceans)     : {t2_total:>18,} cells ({t2_total / 1e12:.4f}T)")
    print(f"  Exact Sum Check                  : {t1a_total + t1b_total + t2_total:>18,} == {total_cells:,}")

    assert t1a_total <= TIER1A_CAPACITY_CEIL
    assert t1b_total <= TIER1B_CAPACITY_CEIL
    assert t2_total <= TIER2_CAPACITY_CEIL


if __name__ == "__main__":
    main()
