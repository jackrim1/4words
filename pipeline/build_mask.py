"""Build 2-Tier Spatial Tier Mask (data/generated/tier_mask.bin): Habited vs. Non-inhabited.

2-Tier Architecture:
  - Tier 1 (code 1 — Habited):
      Land (+ ~4 km coastal buffer) within 75 km of any mapped settlement of >= 5,000 people
      (Natural Earth 10m Populated Places, excluding Antarctica lat < -60°).
      Covers all cities, suburbs, towns, villages, farmland, coastlines, and populated parks
      (London, Ben Nevis, Lake District, Cornwall, Swiss Alps, rural Kansas, Hokkaido, etc.)
      using ONLY the elite top prefix: Top 600 Adj × Top 450 Verb × Top 3,680 Noun!
  - Tier 2 (code 0 — Non-inhabited):
      Open Oceans + Antarctica + Greenland ice sheet + High Arctic + Sahara + Rub' al Khali +
      deep Amazon + central Australian Outback + remote Siberia.
      Uses the disjoint complement inside the exact same 750 Adj × 600 Verb × 8,500 Noun lists!

Binary format (little-endian, version 2):
  - Header (24 bytes):
      magic:       4 bytes  b"FWMK"
      version:     uint32   2
      tile_size:   uint32   1024
      n_bands:     uint32   4884
      total_runs:  uint32   count of RLE runs across all bands
      reserved:    uint32   0
  - Band cumulative tier cell counts BEFORE each band + final totals:
      (n_bands + 1) * 2 * uint64  (78,160 bytes)
      Index [b * 2 + 0] = Tier 1 (Habited), [b * 2 + 1] = Tier 2 (Non-inhabited)
  - Band run start offsets:
      (n_bands + 1) * uint32  (19,540 bytes)
  - RLE runs:
      total_runs * uint16
      Top 2 bits = code (1 = Habited/Tier 1, 0 = Non-inhabited/Tier 2),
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

# Habited proximity definition
HABITED_RADIUS_KM = 75.0
HABITED_MIN_POP = 5000
EARTH_RADIUS_KM = 6371.0

# 2-Tier capacities matching src/core/packer.js (nested elite prefix inside 750x600x8500)
HABITED_CAPACITY = 3_795_862_500_000        # 600 * 450 * 3750 * 3749
NON_INHABITED_CAPACITY = 28_712_812_500_000 # 32,508,675,000,000 - HABITED_CAPACITY

CODE_NON_INHABITED = 0  # Tier 2
CODE_HABITED = 1        # Tier 1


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

    print(f"2/5 Rasterizing ne_50m_land.geojson + 1-tile (~4 km) coastal buffer onto {N_BANDS} bands...")
    raw_land = rasterize_polygons_scanline(RAW / "ne_50m_land.geojson", band_lats, band_ntiles)
    land_buffered = dilate_1_tile(raw_land, band_ntiles)

    print(f"3/5 Intersecting with {HABITED_RADIUS_KM:.0f} km Habited settlement disks (excl. Antarctica)...")
    hab_disks = rasterize_habited_disks(
        RAW / "ne_10m_populated_places_simple.geojson", band_lats, band_ntiles
    )

    print("4/5 Encoding RLE and computing exact per-band Habited & Non-inhabited cell counts...")
    cum_counts = np.zeros((N_BANDS + 1, 2), dtype=np.uint64)
    run_offsets = np.zeros(N_BANDS + 1, dtype=np.uint32)
    all_runs: list[int] = []

    for b in range(N_BANDS):
        r0 = b * TILE_SIZE
        r1 = min(N_LAT, r0 + TILE_SIZE)
        nrows = r1 - r0
        cols = int(n_lon[r0])
        codes = (land_buffered[b] & hab_disks[b]).astype(np.uint8)  # 1 = Habited, 0 = Non-inhabited

        band_runs = encode_band_rle(codes)
        run_offsets[b] = len(all_runs)
        all_runs.extend(band_runs)

        full_tiles = cols // TILE_SIZE
        rem_cells = cols % TILE_SIZE

        hab_per_row = int(codes[:full_tiles].sum()) * TILE_SIZE
        if rem_cells > 0 and codes[full_tiles] == CODE_HABITED:
            hab_per_row += rem_cells
        unhab_per_row = cols - hab_per_row

        cum_counts[b + 1, 0] = cum_counts[b, 0] + np.uint64(hab_per_row * nrows)
        cum_counts[b + 1, 1] = cum_counts[b, 1] + np.uint64(unhab_per_row * nrows)

    run_offsets[N_BANDS] = len(all_runs)

    t1_total = int(cum_counts[N_BANDS, 0])
    t2_total = int(cum_counts[N_BANDS, 1])
    assert t1_total + t2_total == total_cells, "Habited + Non-inhabited totals do not sum to Earth cells!"

    print(f"5/5 Writing {OUT}...")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIIIII", b"FWMK", 2, TILE_SIZE, N_BANDS, len(all_runs), 0)
    runs_arr = np.array(all_runs, dtype="<u2")
    with open(OUT, "wb") as fh:
        fh.write(header)
        fh.write(cum_counts.astype("<u8").tobytes())
        fh.write(run_offsets.astype("<u4").tobytes())
        fh.write(runs_arr.tobytes())

    elapsed = time.perf_counter() - t0
    size_kb = OUT.stat().st_size / 1024.0
    surplus = HABITED_CAPACITY - t1_total
    print(f"\nDone in {elapsed:.2f}s — {OUT.name}: {size_kb:.1f} KB ({len(all_runs):,} RLE runs)")
    print(f"  Tier 1 (Habited <=75km):   {t1_total:>18,} cells ({t1_total / 1e12:.4f}T / cap {HABITED_CAPACITY / 1e12:.4f}T, surplus {surplus / 1e9:.1f}B) — OK")
    print(f"  Tier 2 (Non-inhabited):    {t2_total:>18,} cells ({t2_total / 1e12:.4f}T / cap {NON_INHABITED_CAPACITY / 1e12:.4f}T) — OK")
    print(f"  Exact Sum Check:           {t1_total + t2_total:>18,} == {total_cells:,}")

    assert t1_total <= HABITED_CAPACITY, f"Habited exceeded capacity: {t1_total:,} > {HABITED_CAPACITY:,}"
    assert t2_total <= NON_INHABITED_CAPACITY, f"Non-inhabited exceeded capacity: {t2_total:,} > {NON_INHABITED_CAPACITY:,}"


if __name__ == "__main__":
    main()
