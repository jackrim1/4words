"""Simulate & Benchmark Reduced Spatial Masks (OSM-Fused Kontur + NE 10m Urban + GeoNames + English Priority).

Builds candidate FWMK v3 masks into `data/cache/spatial/masks/` (WITHOUT modifying production
`data/generated/tier_mask.bin`) and evaluates EVERY candidate on the exact same
1,000-random-per-tier spatial audit suite (`pipeline/spatial_eval.py`).

Candidates compared against Baseline v0.2 (1,134B Tier 1):
  - Cand A (OSM-Global-4km)      : Language-neutral true OSM/Kontur urban + suburbs
  - Cand B (EngFirst-Bal-4km)    : Anglosphere full towns/villages + High-English suburbs + Global cities
  - Cand C (EngPrime-4km)        : Tighter Anglosphere + High-English urban + Global megacity cores
  - Cand D (AngloUltra-4km)      : Ultra-focused Anglosphere urban/towns + top global hubs
  - Cand C-2km (EngPrime-2km)    : Same as Cand C with 4x sharper 2 km tiles (TILE_SIZE=512)
"""

from __future__ import annotations

import json
import math
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data/raw"
CACHE_DIR = ROOT / "data/cache/spatial"
MASK_OUT_DIR = CACHE_DIR / "masks"
EVAL_DIR = ROOT / "data/eval"

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from english_prevalence import country_english_group, country_english_pct
from spatial_eval import (
    DELTA_LAT_DEG,
    HEX_R6_AREA_KM2,
    N_LAT,
    SpatialGroundTruth,
    audit_mask,
    get_grid_tables,
    merc_to_lonlat,
    print_audit_report,
)

CODE_WILDERNESS = 0
CODE_RURAL = 1
CODE_PRIME = 2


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


def erode_1_tile_list(masks: list[np.ndarray], band_ntiles: np.ndarray) -> list[np.ndarray]:
    inv = [1 - m for m in masks]
    dil_inv = dilate_1_tile_list(inv, band_ntiles)
    return [1 - d for d in dil_inv]


def close_1_tile_holes(masks: list[np.ndarray], band_ntiles: np.ndarray) -> list[np.ndarray]:
    """Morphological closing (dilate then erode): fills tiny 1-tile urban parks/airports without expanding edges!"""
    return erode_1_tile_list(dilate_1_tile_list(masks, band_ntiles), band_ntiles)


def build_tile_layers(tile_size: int, gt: SpatialGroundTruth) -> dict:
    """Build exact per-band tile arrays for pop_km2, urban_10m, land_buf, city_max_pop, country_eng, is_e1."""
    t0 = time.perf_counter()
    n_lon, _ = get_grid_tables()
    n_bands = math.ceil(N_LAT / tile_size)
    band_lats = np.empty(n_bands, dtype=np.float64)
    band_ntiles = np.empty(n_bands, dtype=np.int32)
    for b in range(n_bands):
        r0 = b * tile_size
        r1 = min(N_LAT, r0 + tile_size)
        band_lats[b] = -90.0 + ((r0 + r1) * 0.5) * DELTA_LAT_DEG
        cols = int(n_lon[r0])
        band_ntiles[b] = (cols + tile_size - 1) // tile_size

    band_offsets = np.zeros(n_bands + 1, dtype=np.int64)
    np.cumsum(band_ntiles, out=band_offsets[1:])
    total_tiles = int(band_offsets[n_bands])
    print(f"  Rasterizing ground-truth onto tile_size={tile_size} ({n_bands:,} bands, {total_tiles:,} tiles)...")

    # 1. Stamp Kontur OSM-fused population (exact bbox footprint of every H3 r6 hex -> max pop/km2 per tile)
    pop_km2_flat = np.zeros(total_tiles, dtype=np.float32)
    con = sqlite3.connect(str(CACHE_DIR / "kontur_population_r6.gpkg"))
    rows = con.execute(
        "SELECT r.minx, r.maxx, r.miny, r.maxy, p.population "
        "FROM rtree_population_geom r JOIN population p ON p.fid = r.id"
    ).fetchall()
    con.close()
    arr = np.array(rows, dtype=np.float64)
    # Shrink bbox slightly (inset 12%) so hexagonal corners don't over-bloat into neighbor tiles
    cx = (arr[:, 0] + arr[:, 1]) * 0.5
    cy = (arr[:, 2] + arr[:, 3]) * 0.5
    hx = (arr[:, 1] - arr[:, 0]) * 0.44
    hy = (arr[:, 3] - arr[:, 2]) * 0.44
    lon_lo, lat_lo = merc_to_lonlat(cx - hx, cy - hy)
    lon_hi, lat_hi = merc_to_lonlat(cx + hx, cy + hy)
    dens = (arr[:, 4] / HEX_R6_AREA_KM2).astype(np.float32)

    band_step_deg = tile_size * DELTA_LAT_DEG
    b_lo = np.clip(np.floor((lat_lo + 90.0) / band_step_deg).astype(np.int32), 0, n_bands - 1)
    b_hi = np.clip(np.floor((lat_hi + 90.0) / band_step_deg).astype(np.int32), 0, n_bands - 1)

    # Sort descending by density? Better: np.maximum.at per band offset!
    # Most hexagons span 1-2 bands at 4km (or 2-4 bands at 2km). Fast vectorized loop by band span!
    max_span = int((b_hi - b_lo).max())
    for db in range(max_span + 1):
        mask = (b_lo + db) <= b_hi
        if not mask.any():
            continue
        bb = b_lo[mask] + db
        nt = band_ntiles[bb]
        offs = band_offsets[bb]
        t0_i = np.clip(np.floor((lon_lo[mask] + 180.0) * (nt / 360.0)).astype(np.int32), 0, nt - 1)
        t1_i = np.clip(np.floor((lon_hi[mask] + 180.0) * (nt / 360.0)).astype(np.int32), 0, nt - 1)
        d_sub = dens[mask]
        # Handle normal (non-wrapping) spans
        normal = t1_i >= t0_i
        if normal.any():
            o_n = offs[normal]
            a_n = t0_i[normal]
            b_n = t1_i[normal]
            dn = d_sub[normal]
            max_dt = int((b_n - a_n).max())
            for dt in range(min(max_dt + 1, 12)):
                m2 = (a_n + dt) <= b_n
                if not m2.any():
                    break
                np.maximum.at(pop_km2_flat, o_n[m2] + a_n[m2] + dt, dn[m2])

    # 2. Sample cached 0.02° NE 10m urban raster & 0.05° country raster for every tile center (fast per-band!)
    urban_flat = np.zeros(total_tiles, dtype=np.uint8)
    eng_pct_flat = np.zeros(total_tiles, dtype=np.float32)
    is_e1_flat = np.zeros(total_tiles, dtype=np.uint8)

    c_nr, c_nc = gt.country_grid.shape
    u_nr, u_nc = gt.urban_grid.shape
    for b in range(n_bands):
        nt = int(band_ntiles[b])
        s = int(band_offsets[b])
        e = int(band_offsets[b + 1])
        lat = float(band_lats[b])
        lons = -180.0 + (np.arange(nt, dtype=np.float64) + 0.5) * (360.0 / nt)

        ur = max(0, min(u_nr - 1, int(math.floor((lat + 90.0) / gt.urban_step))))
        uc = np.clip(np.floor((lons + 180.0) / gt.urban_step).astype(np.int32), 0, u_nc - 1)
        urban_flat[s:e] = gt.urban_grid[ur, uc]

        cr = max(0, min(c_nr - 1, int(math.floor((lat + 90.0) / gt.country_step))))
        cc = np.clip(np.floor((lons + 180.0) / gt.country_step).astype(np.int32), 0, c_nc - 1)
        cids = gt.country_grid[cr, cc]
        eng_pct_flat[s:e] = gt.eng_pct_by_cid[cids]
        is_e1_flat[s:e] = gt.is_e1_by_cid[cids].astype(np.uint8)

    # 3. Stamp GeoNames cities500 max population onto exact containing tile (tight 1-tile stamp!)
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
            b = max(0, min(n_bands - 1, int(math.floor((lat + 90.0) / band_step_deg))))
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

    # Coastal city country fallback: if a coastal tile was outside 0.05° country polygon, inherit city's country!
    no_country = (eng_pct_flat == 0.0) & (city_eng_flat > 0.0)
    eng_pct_flat[no_country] = city_eng_flat[no_country]
    is_e1_flat |= city_e1_flat

    # Exclude Antarctica (lat <= -60) cleanly
    for b in range(n_bands):
        if band_lats[b] <= -60.0:
            s, e = int(band_offsets[b]), int(band_offsets[b + 1])
            pop_km2_flat[s:e] = 0.0
            urban_flat[s:e] = 0
            city_pop_flat[s:e] = 0

    print(f"    Built tile layers in {time.perf_counter() - t0:.2f}s")
    return {
        "tile_size": tile_size,
        "n_bands": n_bands,
        "band_lats": band_lats,
        "band_ntiles": band_ntiles,
        "band_offsets": band_offsets,
        "pop_km2": pop_km2_flat,
        "urban": urban_flat,
        "city_pop": city_pop_flat,
        "eng_pct": eng_pct_flat,
        "is_e1": is_e1_flat,
    }


def write_fwmk_v3(
    out_path: Path,
    tile_size: int,
    band_ntiles: np.ndarray,
    t1_bands: list[np.ndarray],
    t2_bands: list[np.ndarray],
) -> None:
    n_lon, _ = get_grid_tables()
    n_bands = len(band_ntiles)
    cum_counts = np.zeros((n_bands + 1, 3), dtype=np.uint64)
    run_offsets = np.zeros(n_bands + 1, dtype=np.uint32)
    all_runs: list[int] = []

    for b in range(n_bands):
        r0 = b * tile_size
        r1 = min(N_LAT, r0 + tile_size)
        nrows = r1 - r0
        cols = int(n_lon[r0])

        is_t1 = t1_bands[b]
        is_t2 = t2_bands[b] & (1 - is_t1)
        codes = (is_t1 * CODE_PRIME + is_t2 * CODE_RURAL).astype(np.uint8)

        run_offsets[b] = len(all_runs)
        all_runs.extend(encode_band_rle(codes))

        full_tiles = cols // tile_size
        rem_cells = cols % tile_size

        t1_row = int((codes[:full_tiles] == CODE_PRIME).sum()) * tile_size
        t2_row = int((codes[:full_tiles] == CODE_RURAL).sum()) * tile_size
        if rem_cells > 0:
            lc = int(codes[full_tiles])
            if lc == CODE_PRIME:
                t1_row += rem_cells
            elif lc == CODE_RURAL:
                t2_row += rem_cells
        t3_row = cols - t1_row - t2_row

        cum_counts[b + 1, 0] = cum_counts[b, 0] + np.uint64(t1_row * nrows)
        cum_counts[b + 1, 1] = cum_counts[b, 1] + np.uint64(t2_row * nrows)
        cum_counts[b + 1, 2] = cum_counts[b, 2] + np.uint64(t3_row * nrows)

    run_offsets[n_bands] = len(all_runs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIIIII", b"FWMK", 3, tile_size, n_bands, len(all_runs), 3)
    with open(out_path, "wb") as fh:
        fh.write(header)
        fh.write(cum_counts.astype("<u8").tobytes())
        fh.write(run_offsets.astype("<u4").tobytes())
        fh.write(np.array(all_runs, dtype="<u2").tobytes())


def split_flat_to_bands(flat: np.ndarray, band_offsets: np.ndarray) -> list[np.ndarray]:
    n_bands = len(band_offsets) - 1
    return [flat[int(band_offsets[b]) : int(band_offsets[b + 1])] for b in range(n_bands)]


def build_candidate(name: str, layers: dict, t1_flat: np.ndarray, t2_flat: np.ndarray, *, close_t1: bool = True) -> Path:
    t1_b = split_flat_to_bands(t1_flat.astype(np.uint8), layers["band_offsets"])
    t2_b = split_flat_to_bands(t2_flat.astype(np.uint8), layers["band_offsets"])
    if close_t1:
        # Fill 1-tile urban parks/airports/waterfronts inside city cores without expanding outer fringes
        t1_b = close_1_tile_holes(t1_b, layers["band_ntiles"])
    out = MASK_OUT_DIR / f"{name}.bin"
    write_fwmk_v3(out, layers["tile_size"], layers["band_ntiles"], t1_b, t2_b)
    return out


def make_rules_A(L: dict) -> tuple[np.ndarray, np.ndarray]:
    """Candidate A: Pure OSM/Kontur Global True-Urban (Language-Neutral)."""
    pop, urb, cpop = L["pop_km2"], L["urban"] > 0, L["city_pop"]
    t1 = urb | (pop >= 300.0) | (cpop >= 100_000)
    t2 = (pop >= 25.0) | (cpop >= 2_000)
    return t1, t2


def make_rules_B(L: dict) -> tuple[np.ndarray, np.ndarray]:
    """Candidate B: English-First Balanced (Anglosphere Towns + High-English Suburbs + Global Cities)."""
    pop, urb, cpop, eng, e1 = L["pop_km2"], L["urban"] > 0, L["city_pop"], L["eng_pct"], L["is_e1"] > 0
    e2 = (~e1) & (eng >= 0.45)
    e3 = (~e1) & (~e2)

    t1_e1 = e1 & (urb | (pop >= 50.0) | (cpop >= 1_000))
    t1_e2 = e2 & (urb | (pop >= 250.0) | (cpop >= 25_000))
    t1_e3 = e3 & ((urb & (pop >= 200.0)) | (pop >= 1_000.0) | (cpop >= 250_000))
    t1 = t1_e1 | t1_e2 | t1_e3

    t2 = urb | (pop >= 25.0) | (e1 & (cpop >= 500)) | (e2 & (cpop >= 1_000)) | (e3 & (cpop >= 5_000))
    return t1, t2


def make_rules_C(L: dict) -> tuple[np.ndarray, np.ndarray]:
    """Candidate C: English-Prime Compact (~8-11x smaller than v0.2!) + Global Megacities."""
    pop, urb, cpop, eng, e1 = L["pop_km2"], L["urban"] > 0, L["city_pop"], L["eng_pct"], L["is_e1"] > 0
    e2 = (~e1) & (eng >= 0.50)
    e3 = (~e1) & (~e2)

    t1_e1 = e1 & (urb | (pop >= 75.0) | (cpop >= 2_000))
    t1_e2 = e2 & ((urb & (pop >= 200.0)) | (pop >= 500.0) | (cpop >= 100_000))
    t1_e3 = e3 & ((pop >= 2_500.0) | (cpop >= 1_000_000))
    t1 = t1_e1 | t1_e2 | t1_e3

    t2 = urb | (pop >= 30.0) | (cpop >= 2_000)
    return t1, t2


def make_rules_D(L: dict) -> tuple[np.ndarray, np.ndarray]:
    """Candidate D: Ultra-Focused Anglosphere Core + Top World Hubs (~15-20x smaller than v0.2!)."""
    pop, urb, cpop, eng, e1 = L["pop_km2"], L["urban"] > 0, L["city_pop"], L["eng_pct"], L["is_e1"] > 0
    e2 = (~e1) & (eng >= 0.55)
    e3 = (~e1) & (~e2)

    t1_e1 = e1 & (urb | (pop >= 100.0) | (cpop >= 3_000))
    t1_e2 = e2 & ((pop >= 1_000.0) | (cpop >= 250_000))
    t1_e3 = e3 & ((pop >= 5_000.0) | (cpop >= 2_000_000))
    t1 = t1_e1 | t1_e2 | t1_e3

    t2 = urb | (pop >= 30.0) | (cpop >= 2_000)
    return t1, t2


def main() -> None:
    gt = SpatialGroundTruth()
    reports: list[dict] = []

    # 0. Baseline v0.2
    baseline_rep = audit_mask(ROOT / "data/generated/tier_mask.bin", gt, label="Baseline v0.2 (30km NE disks)")
    reports.append(baseline_rep)

    # 1. Build 4km tile layers once & evaluate A, B, C, D
    L4 = build_tile_layers(1024, gt)
    specs_4km = [
        ("cand_a_osm_global_4km", "Cand A: OSM/Kontur Global True-Urban (4km)", make_rules_A),
        ("cand_b_eng_balanced_4km", "Cand B: English-First Balanced + Global Cities (4km)", make_rules_B),
        ("cand_c_eng_prime_4km", "Cand C: English-Prime Compact + Megacities (4km)", make_rules_C),
        ("cand_d_anglo_ultra_4km", "Cand D: Anglosphere Ultra-Focused + World Hubs (4km)", make_rules_D),
    ]
    for slug, label, fn in specs_4km:
        t1, t2 = fn(L4)
        p = build_candidate(slug, L4, t1, t2, close_t1=True)
        rep = audit_mask(p, gt, label=label)
        reports.append(rep)
        print_audit_report(rep)

    # 2. Build sharper 2km tile layers (TILE_SIZE=512) & evaluate Cand C-2km
    L2 = build_tile_layers(512, gt)
    t1_2, t2_2 = make_rules_C(L2)
    p2 = build_candidate("cand_c_eng_prime_2km", L2, t1_2, t2_2, close_t1=True)
    rep2 = audit_mask(p2, gt, label="Cand C-2km: English-Prime Compact (2km sharp tiles)")
    reports.append(rep2)
    print_audit_report(rep2)

    # 3. Print compact side-by-side summary table
    print("\n" + "=" * 124)
    print("SIDE-BY-SIDE TIER 1 (PRIME POPULATED) COMPARISON — 1,000 RANDOM SAMPLES EACH")
    print("=" * 124)
    hdr = (
        f"{'Candidate':<42} | {'T1 Cells':>8} | {'Shrink':>6} | {'T2 Cells':>8} | {'Mask gz':>7} | "
        f"{'Pop%':>5} | {'Waste%':>6} | {'Med/km2':>7} | {'Anglo%':>6} | {'WPop%':>5} | {'E1Pop%':>6} | {'EngPop%':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    base_t1 = reports[0]["tiers"][1]["cells"]
    for r in reports:
        s1 = r["tiers"][1]
        s2 = r["tiers"][2]
        pc = s1["pop_coverage"]
        shrink = base_t1 / max(1, s1["cells"])
        print(
            f"{r['label'][:42]:<42} | {s1['cells_billions']:>7.1f}B | {shrink:>5.1f}x | {s2['cells_billions']:>7.1f}B | "
            f"{r['gzip_kb']:>5.0f}KB | {s1['populated_pct']:>4.1f}% | {s1['empty_waste_pct']:>5.1f}% | "
            f"{s1['median_pop_km2']:>7.1f} | {s1['anglosphere_pct']:>5.1f}% | {pc['world_pop_pct']:>4.1f}% | "
            f"{pc['e1_pop_pct']:>5.1f}% | {pc['eng_pop_pct']:>6.1f}%"
        )

    out_json = EVAL_DIR / "spatial_mask_experiments.json"
    out_json.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full comparison report to {out_json}")


if __name__ == "__main__":
    main()
