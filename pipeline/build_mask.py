"""Build 4-Tier Sharp 2 km Spatial Tier Mask (data/generated/tier_mask.bin, FWMK v4).

Replaces naive v0.2 30 km / 75 km Natural Earth disks (~33% empty desert/steppe waste!)
with real-world OSM-fused settlement footprints + English-speaking priority at ~2.05 km
resolution (TILE_SIZE = 512, 4x sharper area than v0.2's 4.1 km tiles):

  Data sources (open CC-BY / Public Domain, cached in data/cache/spatial/):
    - Kontur Population H3 r6 (2.02M hexagons fusing OpenStreetMap buildings/residential
      + GHSL + Meta HRSL + Microsoft Building Footprints across all 8.03B humans)
    - Natural Earth 10m Urban Areas (high-resolution built-up city/town polygons)
    - GeoNames cities500 (237,848 named cities, towns & villages down to pop 500)
    - Natural Earth 10m Admin-0 Countries (with 1-tile coastal dilation for coastal hubs)

  4-Tier Geography (uses ALL 4 codes of the existing 2-bit RLE runs — zero extra bits/run!):
    - Tier 1 (code 3 — Prime Populated, ~65-80B cells, ~15x smaller than v0.2!):
        * Core Anglosphere (US, GB, CA, AU, NZ, IE, SG, ...): all urban areas, suburbs,
          towns, popular villages, parks & airports (urban_10m | pop>=120/km2 | city>=2,500)
        * High-English Europe & Global Hubs (eng>=45%): dense urban cores & suburbs
          ((urban_10m & pop>=400/km2) | pop>=1,200/km2 | city>=200,000)
        * Rest of World: top global megacities (pop>=4,500/km2 | city>=1,500,000)
        * 1-tile morphological closing fills urban parks/airports without bloating outer fringes
    - Tier 2 (code 2 — Global Urban & Towns, ~420-520B cells):
        * All remaining real global urban areas, suburbs & towns
          (urban_10m | pop>=250/km2 | city>=15,000 | (Anglosphere & (pop>=25/km2 | city>=500)))
    - Tier 3 (code 1 — Rural Habited, ~1,100-1,350B cells):
        * All remaining inhabited countryside & villages (pop>=20/km2 | city>=1,000)
    - Tier 4 (code 0 — Wilderness & Oceans, ~29,900-30,200B cells):
        * Empty Mongolian steppe, Sahara, Outback, deep Amazon, Siberia, Greenland,
          Antarctica & open oceans.

Binary format (little-endian, FWMK v4):
  - Header (24 bytes):
      magic:       4 bytes  b"FWMK"
      version:     uint32   4
      tile_size:   uint32   512       (~2.05 km tiles; ZONE_ROWS 4096 is exact multiple 8x512!)
      n_bands:     uint32   9768
      total_runs:  uint32   count of RLE runs across all bands
      num_tiers:   uint32   4
  - Band cumulative tier cell counts BEFORE each band + final totals:
      (n_bands + 1) * 4 * uint64  (312,608 bytes)
      Index [b * 4 + 0] = Tier 1 (Prime Populated, code 3)
      Index [b * 4 + 1] = Tier 2 (Global Urban & Towns, code 2)
      Index [b * 4 + 2] = Tier 3 (Rural Habited, code 1)
      Index [b * 4 + 3] = Tier 4 (Wilderness & Oceans, code 0)
  - Band run start offsets:
      (n_bands + 1) * uint32  (39,076 bytes)
  - RLE runs:
      total_runs * uint16
      Top 2 bits = code (3=T1, 2=T2, 1=T3, 0=T4), bottom 14 bits = run_len in [1, 16383].
"""

from __future__ import annotations

import gzip
import math
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data/cache/spatial"
OUT = ROOT / "data/generated/tier_mask.bin"

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from english_prevalence import country_english_group, country_english_pct
from spatial_eval import (
    DELTA_LAT_DEG,
    HEX_R6_AREA_KM2,
    N_LAT,
    SpatialGroundTruth,
    get_grid_tables,
    merc_to_lonlat,
)

TILE_SIZE = 512  # ~2.05 km tiles (exact divisor of ZONE_ROWS=4096 -> constant nLon per band!)
N_BANDS = math.ceil(N_LAT / TILE_SIZE)  # 9,768

CODE_WILDERNESS = 0  # Tier 4
CODE_RURAL = 1       # Tier 3
CODE_GLOBAL_URB = 2  # Tier 2
CODE_PRIME = 3       # Tier 1

# Target capacity ceilings (verified by build_neural_tables.py & src/core/packer.js)
TIER1_CAPACITY_CEIL = 95_000_000_000        # ~65-80B actual (Ultra-Prime Storybook Core!)
TIER2_CAPACITY_CEIL = 700_000_000_000       # ~420-520B actual (Global Urban & Towns)
TIER3_CAPACITY_CEIL = 1_800_000_000_000     # ~1,100-1,350B actual (Global Rural Habited)
TIER4_CAPACITY_CEIL = 36_000_000_000_000    # ~30,000B actual (Wilderness & Oceans)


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


def dilate_1_tile_list(masks: list[np.ndarray], band_ntiles: np.ndarray) -> list[np.ndarray]:
    n_bands = len(masks)
    horiz: list[np.ndarray] = []
    for b in range(n_bands):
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
    for b in range(n_bands):
        nt = int(band_ntiles[b])
        out = horiz[b].copy()
        for nb in (b - 1, b + 1):
            if 0 <= nb < n_bands and horiz[nb].any():
                nm = horiz[nb]
                n_nt = len(nm)
                if n_nt == nt:
                    out |= nm
                else:
                    idx = np.clip((np.arange(nt) * n_nt) // nt, 0, n_nt - 1)
                    out |= nm[idx]
        out_all.append(out)
    return out_all


def close_1_tile_holes(masks: list[np.ndarray], band_ntiles: np.ndarray) -> list[np.ndarray]:
    """Morphological closing (dilate then erode): fills tiny urban park/airport holes cleanly."""
    dil = dilate_1_tile_list(masks, band_ntiles)
    inv = [1 - m for m in dil]
    dil_inv = dilate_1_tile_list(inv, band_ntiles)
    return [1 - d for d in dil_inv]


def dilate_country_grid_coastal(cgrid: np.ndarray) -> np.ndarray:
    """Fill 1-pixel (~5.5 km) ocean edge around coastlines with adjacent country ID without overwriting land."""
    out = cgrid.copy()
    nr, nc = cgrid.shape
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        shifted = np.roll(np.roll(cgrid, dr, axis=0), dc, axis=1)
        if dr == -1:
            shifted[-1, :] = 0
        elif dr == 1:
            shifted[0, :] = 0
        fill = (out == 0) & (shifted > 0)
        out[fill] = shifted[fill]
    return out


def main() -> None:
    t0 = time.perf_counter()
    print(f"1/6 Computing exact WGS84 zoned N_LON(r) for TILE_SIZE={TILE_SIZE} (~{TILE_SIZE*4/1000:.2f} km)...")
    n_lon, _ = get_grid_tables()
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

    band_offsets = np.zeros(N_BANDS + 1, dtype=np.int64)
    np.cumsum(band_ntiles, out=band_offsets[1:])
    total_tiles = int(band_offsets[N_BANDS])
    print(f"    Grid: {N_BANDS:,} bands, {total_tiles:,} tiles (~2.05 km each)")

    print("2/6 Loading ground-truth country & 10m urban rasters (+ 1-pixel coastal country dilation)...")
    gt = SpatialGroundTruth(CACHE_DIR)
    cgrid_coastal = dilate_country_grid_coastal(gt.country_grid)

    print("3/6 Rasterizing 2.02M Kontur OSM-fused population hexagons onto 2 km tile grid...")
    pop_km2_flat = np.zeros(total_tiles, dtype=np.float32)
    con = sqlite3.connect(str(CACHE_DIR / "kontur_population_r6.gpkg"))
    rows = con.execute(
        "SELECT r.minx, r.maxx, r.miny, r.maxy, p.population "
        "FROM rtree_population_geom r JOIN population p ON p.fid = r.id"
    ).fetchall()
    con.close()
    arr = np.array(rows, dtype=np.float64)
    # Inset hexagon bounding box slightly so rectangular corners don't over-bloat into empty neighbor tiles
    cx = (arr[:, 0] + arr[:, 1]) * 0.5
    cy = (arr[:, 2] + arr[:, 3]) * 0.5
    hx = (arr[:, 1] - arr[:, 0]) * 0.43
    hy = (arr[:, 3] - arr[:, 2]) * 0.43
    lon_lo, lat_lo = merc_to_lonlat(cx - hx, cy - hy)
    lon_hi, lat_hi = merc_to_lonlat(cx + hx, cy + hy)
    dens = (arr[:, 4] / HEX_R6_AREA_KM2).astype(np.float32)

    band_step_deg = TILE_SIZE * DELTA_LAT_DEG
    b_lo = np.clip(np.floor((lat_lo + 90.0) / band_step_deg).astype(np.int32), 0, N_BANDS - 1)
    b_hi = np.clip(np.floor((lat_hi + 90.0) / band_step_deg).astype(np.int32), 0, N_BANDS - 1)
    max_span = int((b_hi - b_lo).max())
    for db in range(max_span + 1):
        m = (b_lo + db) <= b_hi
        if not m.any():
            continue
        bb = b_lo[m] + db
        nt = band_ntiles[bb]
        offs = band_offsets[bb]
        t0_i = np.clip(np.floor((lon_lo[m] + 180.0) * (nt / 360.0)).astype(np.int32), 0, nt - 1)
        t1_i = np.clip(np.floor((lon_hi[m] + 180.0) * (nt / 360.0)).astype(np.int32), 0, nt - 1)
        d_sub = dens[m]
        normal = t1_i >= t0_i
        if normal.any():
            o_n, a_n, b_n, dn = offs[normal], t0_i[normal], t1_i[normal], d_sub[normal]
            max_dt = int((b_n - a_n).max())
            for dt in range(min(max_dt + 1, 14)):
                m2 = (a_n + dt) <= b_n
                if not m2.any():
                    break
                np.maximum.at(pop_km2_flat, o_n[m2] + a_n[m2] + dt, dn[m2])

    print("4/6 Mapping Natural Earth 10m urban polygons, coastal country English-prevalence & 237k cities500...")
    urban_flat = np.zeros(total_tiles, dtype=np.uint8)
    eng_pct_flat = np.zeros(total_tiles, dtype=np.float32)
    is_e1_flat = np.zeros(total_tiles, dtype=np.uint8)

    c_nr, c_nc = cgrid_coastal.shape
    u_nr, u_nc = gt.urban_grid.shape
    for b in range(N_BANDS):
        nt = int(band_ntiles[b])
        s, e = int(band_offsets[b]), int(band_offsets[b + 1])
        lat = float(band_lats[b])
        if lat <= -60.0:
            pop_km2_flat[s:e] = 0.0
            continue
        lons = -180.0 + (np.arange(nt, dtype=np.float64) + 0.5) * (360.0 / nt)

        ur = max(0, min(u_nr - 1, int(math.floor((lat + 90.0) / gt.urban_step))))
        uc = np.clip(np.floor((lons + 180.0) / gt.urban_step).astype(np.int32), 0, u_nc - 1)
        urban_flat[s:e] = gt.urban_grid[ur, uc]

        cr = max(0, min(c_nr - 1, int(math.floor((lat + 90.0) / gt.country_step))))
        cc = np.clip(np.floor((lons + 180.0) / gt.country_step).astype(np.int32), 0, c_nc - 1)
        cids = cgrid_coastal[cr, cc]
        eng_pct_flat[s:e] = gt.eng_pct_by_cid[cids]
        is_e1_flat[s:e] = gt.is_e1_by_cid[cids].astype(np.uint8)

    city_pop_flat = np.zeros(total_tiles, dtype=np.int32)
    city_e1_flat = np.zeros(total_tiles, dtype=np.uint8)
    city_eng_flat = np.zeros(total_tiles, dtype=np.float32)
    with open(CACHE_DIR / "cities500.txt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split("\t")
            if len(parts) < 15:
                continue
            lat = float(parts[4])
            lon = float(parts[5])
            if lat <= -60.0:
                continue
            iso = parts[8]
            pop = int(parts[14]) if parts[14].isdigit() else 500
            b = max(0, min(N_BANDS - 1, int(math.floor((lat + 90.0) / band_step_deg))))
            nt = int(band_ntiles[b])
            t = max(0, min(nt - 1, int(math.floor((lon + 180.0) * nt / 360.0))))
            idx = int(band_offsets[b]) + t
            if pop > city_pop_flat[idx]:
                city_pop_flat[idx] = pop
            ep = country_english_pct(iso)
            if ep > city_eng_flat[idx]:
                city_eng_flat[idx] = ep
            if country_english_group(iso) == "E1_ANGLOSPHERE":
                city_e1_flat[idx] = 1

    no_country = (eng_pct_flat == 0.0) & (city_eng_flat > 0.0)
    eng_pct_flat[no_country] = city_eng_flat[no_country]
    is_e1_flat |= city_e1_flat

    print("5/6 Classifying 4 spatial tiers & applying 1-tile urban hole-closing...")
    urb = urban_flat > 0
    e1 = is_e1_flat > 0
    e2 = (~e1) & (eng_pct_flat >= 0.45)
    e3 = (~e1) & (~e2)

    # Tier 1 (Prime Populated — ~65-72B cells, ~16x smaller than v0.2!):
    #   - E1 Core Anglosphere: urban areas, dense suburbs, towns & cozy villages (>=1,800)
    #   - E2 High-English Europe/Global Hubs: dense urban cores & major cities
    #   - E3 Rest of World: top global megacity cores
    t1_flat = (
        (e1 & (urb | (pop_km2_flat >= 180.0) | (city_pop_flat >= 1_800)))
        | (e2 & ((urb & (pop_km2_flat >= 550.0)) | (pop_km2_flat >= 1_400.0) | (city_pop_flat >= 250_000)))
        | (e3 & ((pop_km2_flat >= 5_000.0) | (city_pop_flat >= 1_500_000)))
    ).astype(np.uint8)

    # Tier 2 (Global Urban & Towns — ~420-520B cells):
    t2_flat = (
        urb
        | (pop_km2_flat >= 250.0)
        | (city_pop_flat >= 15_000)
        | (e1 & ((pop_km2_flat >= 25.0) | (city_pop_flat >= 500)))
    ).astype(np.uint8)

    # Tier 3 (Rural Habited — ~1,100-1,350B cells):
    t3_flat = ((pop_km2_flat >= 20.0) | (city_pop_flat >= 1_000)).astype(np.uint8)

    t1_bands = [t1_flat[int(band_offsets[b]) : int(band_offsets[b + 1])] for b in range(N_BANDS)]
    t2_bands = [t2_flat[int(band_offsets[b]) : int(band_offsets[b + 1])] for b in range(N_BANDS)]
    t3_bands = [t3_flat[int(band_offsets[b]) : int(band_offsets[b + 1])] for b in range(N_BANDS)]

    # Close 1-tile holes inside Tier 1 (keeps Hyde Park, Central Park, Heathrow inside Prime!)
    t1_bands = close_1_tile_holes(t1_bands, band_ntiles)

    print("6/6 Encoding RLE (FWMK v4) and computing exact per-band 4-tier cell counts...")
    cum_counts = np.zeros((N_BANDS + 1, 4), dtype=np.uint64)
    run_offsets = np.zeros(N_BANDS + 1, dtype=np.uint32)
    all_runs: list[int] = []

    for b in range(N_BANDS):
        r0 = b * TILE_SIZE
        r1 = min(N_LAT, r0 + TILE_SIZE)
        nrows = r1 - r0
        cols = int(n_lon[r0])

        m1 = t1_bands[b]
        m2 = t2_bands[b] & (1 - m1)
        m3 = t3_bands[b] & (1 - m1) & (1 - m2)
        codes = (m1 * CODE_PRIME + m2 * CODE_GLOBAL_URB + m3 * CODE_RURAL).astype(np.uint8)

        run_offsets[b] = len(all_runs)
        all_runs.extend(encode_band_rle(codes))

        full_tiles = cols // TILE_SIZE
        rem_cells = cols % TILE_SIZE

        t1_row = int((codes[:full_tiles] == CODE_PRIME).sum()) * TILE_SIZE
        t2_row = int((codes[:full_tiles] == CODE_GLOBAL_URB).sum()) * TILE_SIZE
        t3_row = int((codes[:full_tiles] == CODE_RURAL).sum()) * TILE_SIZE
        if rem_cells > 0:
            lc = int(codes[full_tiles])
            if lc == CODE_PRIME:
                t1_row += rem_cells
            elif lc == CODE_GLOBAL_URB:
                t2_row += rem_cells
            elif lc == CODE_RURAL:
                t3_row += rem_cells
        t4_row = cols - t1_row - t2_row - t3_row

        cum_counts[b + 1, 0] = cum_counts[b, 0] + np.uint64(t1_row * nrows)
        cum_counts[b + 1, 1] = cum_counts[b, 1] + np.uint64(t2_row * nrows)
        cum_counts[b + 1, 2] = cum_counts[b, 2] + np.uint64(t3_row * nrows)
        cum_counts[b + 1, 3] = cum_counts[b, 3] + np.uint64(t4_row * nrows)

    run_offsets[N_BANDS] = len(all_runs)
    totals = [int(cum_counts[N_BANDS, i]) for i in range(4)]
    assert sum(totals) == total_cells, f"4-tier totals mismatch: {sum(totals)} != {total_cells}"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIIIII", b"FWMK", 4, TILE_SIZE, N_BANDS, len(all_runs), 4)
    runs_arr = np.array(all_runs, dtype="<u2")
    raw_bytes = (
        header
        + cum_counts.astype("<u8").tobytes()
        + run_offsets.astype("<u4").tobytes()
        + runs_arr.tobytes()
    )
    OUT.write_bytes(raw_bytes)

    elapsed = time.perf_counter() - t0
    raw_kb = len(raw_bytes) / 1024.0
    gz_kb = len(gzip.compress(raw_bytes, compresslevel=6)) / 1024.0
    print(f"\nDone in {elapsed:.2f}s — {OUT.name}: {raw_kb:.1f} KB raw / {gz_kb:.1f} KB gzip ({len(all_runs):,} RLE runs)")
    print(f"  Tier 1 (Prime Populated)      : {totals[0]:>18,} cells ({totals[0] / 1e9:>8.2f}B)")
    print(f"  Tier 2 (Global Urban & Towns) : {totals[1]:>18,} cells ({totals[1] / 1e9:>8.2f}B)")
    print(f"  Tier 3 (Rural Habited)        : {totals[2]:>18,} cells ({totals[2] / 1e9:>8.2f}B)")
    print(f"  Tier 4 (Wilderness & Oceans)  : {totals[3]:>18,} cells ({totals[3] / 1e9:>8.2f}B)")
    print(f"  Exact Sum Check               : {sum(totals):>18,} == {total_cells:,}")

    assert totals[0] <= TIER1_CAPACITY_CEIL, f"Tier 1 exceeded ceiling: {totals[0]:,} > {TIER1_CAPACITY_CEIL:,}"
    assert totals[1] <= TIER2_CAPACITY_CEIL, f"Tier 2 exceeded ceiling: {totals[1]:,} > {TIER2_CAPACITY_CEIL:,}"
    assert totals[2] <= TIER3_CAPACITY_CEIL, f"Tier 3 exceeded ceiling: {totals[2]:,} > {TIER3_CAPACITY_CEIL:,}"
    assert totals[3] <= TIER4_CAPACITY_CEIL, f"Tier 4 exceeded ceiling: {totals[3]:,} > {TIER4_CAPACITY_CEIL:,}"


if __name__ == "__main__":
    main()
