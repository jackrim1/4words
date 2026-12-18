"""1,000-Random-Per-Tier Spatial Mask Evaluation & Ground-Truth Audit Suite.

Evaluates ANY FWMK v3 spatial tier mask (`tier_mask.bin`) on:
  1. 1,000 deterministic random cells from EACH tier (Tier 1, Tier 2, Tier 3 = 3,000 points)
     against real-world ground truth:
       - Kontur Population H3 r6 (2.02M hexagons fusing OpenStreetMap + GHSL + Meta HRSL + MS Buildings)
       - GeoNames cities500 (237,848 named cities, towns, and villages worldwide)
       - Natural Earth 10m Urban Areas (high-resolution built-up urban polygons)
       - Natural Earth 10m Admin-0 Countries + empirical English speaker prevalence
  2. Exact global integration across all 2,016,971 Kontur hexagons (8.03B humans):
       - % of global population covered in Tier 1 / Tier 2 / Tier 3
       - % of global English speakers covered in Tier 1 / Tier 2 / Tier 3
       - % of Core Anglosphere population covered in Tier 1 / Tier 2 / Tier 3
  3. 60+ real-world landmark, town, park, and negative-control (empty steppe/wilderness) checks,
     explicitly including the Mongolia example (`47.49853, 101.31074`).
  4. Optional live OpenStreetMap Overpass verification (`--osm-check N`) checking actual
     mapped OSM buildings, streets, residential/commercial landuse, or parks within 750m.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sqlite3
import struct
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data/cache/spatial"
EVAL_DIR = ROOT / "data/eval"
DEFAULT_MASK = ROOT / "data/generated/tier_mask.bin"

# Allow importing sibling modules regardless of cwd
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from english_prevalence import country_english_group, country_english_pct

# Exact WGS84 constants matching src/core/grid.js & pipeline/build_mask.py
WGS84_A = 6378137.0
WGS84_B = 6356752.314245
WGS84_E2 = 1.0 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A)
CELL_SIZE_M = 4.0
MERIDIONAL_M = 20003931.46
N_LAT = math.ceil(MERIDIONAL_M / CELL_SIZE_M)  # 5,000,983
DELTA_LAT_DEG = 180.0 / N_LAT
DELTA_LAT_RAD = math.pi / N_LAT
ZONE_ROWS = 4096
EARTH_RADIUS_KM = 6371.0088
MERC_MAX = 20037508.342789244
HEX_R6_AREA_KM2 = 36.12906  # Mean area of H3 resolution-6 hexagon

# Locked SplitMix64 seeds (matching scripts/build_habited_control_group.mjs)
SEED_TIER = {
    1: 0x4841424954454431,  # "HABITED1"
    2: 0x4841424954454432,  # "HABITED2"
    3: 0x4841424954454433,  # "HABITED3"
    4: 0x57494C4445524E34,  # "WILDERN4"
}

LANDMARK_SUITE = [
    # (category, name, lat, lon)
    # 1. Core Anglosphere Major Cities & Suburbs (expect Tier 1)
    ("anglosphere_city", "Big Ben, London", 51.500729, -0.124625),
    ("anglosphere_city", "Croydon (South London)", 51.3762, -0.0982),
    ("anglosphere_city", "Manchester, UK", 53.4808, -2.2426),
    ("anglosphere_city", "Edinburgh, UK", 55.9533, -3.1883),
    ("anglosphere_city", "Bristol, UK", 51.4545, -2.5879),
    ("anglosphere_city", "Times Square, NYC", 40.7580, -73.9855),
    ("anglosphere_city", "Suburban Austin, TX", 30.4021, -97.7253),
    ("anglosphere_city", "San Francisco, CA", 37.7749, -122.4194),
    ("anglosphere_city", "Chicago, IL", 41.8781, -87.6298),
    ("anglosphere_city", "Seattle, WA", 47.6062, -122.3321),
    ("anglosphere_city", "Toronto, Canada", 43.6532, -79.3832),
    ("anglosphere_city", "Vancouver, Canada", 49.2827, -123.1207),
    ("anglosphere_city", "Sydney Opera House", -33.8568, 151.2153),
    ("anglosphere_city", "Melbourne, Australia", -37.8136, 144.9631),
    ("anglosphere_city", "Auckland, NZ", -36.8485, 174.7633),
    ("anglosphere_city", "Dublin, Ireland", 53.3498, -6.2603),
    ("anglosphere_city", "Singapore", 1.3521, 103.8198),
    # 2. Anglosphere Towns, Villages, Parks & Airports (desirable Tier 1 in English-first designs)
    ("anglosphere_town", "Hyde Park, London", 51.5073, -0.1657),
    ("anglosphere_town", "Heathrow Airport, UK", 51.4700, -0.4543),
    ("anglosphere_town", "Oxford, UK", 51.7520, -1.2577),
    ("anglosphere_town", "Bath, UK", 51.3758, -2.3599),
    ("anglosphere_town", "Bourton-on-the-Water (Cotswolds)", 51.8842, -1.7580),
    ("anglosphere_town", "Keswick (Lake District)", 54.6013, -3.1347),
    ("anglosphere_town", "St Ives, Cornwall", 50.2116, -5.4800),
    ("anglosphere_town", "St Andrews, Scotland", 56.3398, -2.7967),
    ("anglosphere_town", "Central Park, NYC", 40.7829, -73.9654),
    ("anglosphere_town", "Bondi Beach, Sydney", -33.8915, 151.2767),
    ("anglosphere_town", "Queenstown, NZ", -45.0312, 168.6626),
    ("anglosphere_town", "Galway, Ireland", 53.2707, -9.0568),
    ("anglosphere_town", "Aspen, CO", 39.1911, -106.8175),
    ("anglosphere_town", "Banff, Alberta", 51.1784, -115.5708),
    # 3. High-English Europe & Global Hubs
    ("high_english_hub", "Amsterdam, NL", 52.3676, 4.9041),
    ("high_english_hub", "Stockholm, SE", 59.3293, 18.0686),
    ("high_english_hub", "Oslo, NO", 59.9139, 10.7522),
    ("high_english_hub", "Copenhagen, DK", 55.6761, 12.5683),
    ("high_english_hub", "Berlin, DE", 52.5200, 13.4050),
    ("high_english_hub", "Zurich, CH", 47.3769, 8.5417),
    ("high_english_hub", "Vienna, AT", 48.2082, 16.3738),
    ("high_english_hub", "Lisbon, PT", 38.7223, -9.1393),
    ("high_english_hub", "Hong Kong", 22.3193, 114.1694),
    ("high_english_hub", "Dubai, UAE", 25.2048, 55.2708),
    ("high_english_hub", "Cape Town, ZA", -33.9249, 18.4241),
    ("high_english_hub", "Kuala Lumpur, MY", 3.1390, 101.6869),
    ("high_english_hub", "Manila, PH", 14.5995, 120.9842),
    # 4. Major Global Cities (Non-English)
    ("global_city", "Eiffel Tower, Paris", 48.8584, 2.2945),
    ("global_city", "Shibuya, Tokyo", 35.6595, 139.7004),
    ("global_city", "Seoul, South Korea", 37.5665, 126.9780),
    ("global_city", "Madrid, Spain", 40.4168, -3.7038),
    ("global_city", "Rome, Italy", 41.9028, 12.4964),
    ("global_city", "Sao Paulo, Brazil", -23.5505, -46.6333),
    ("global_city", "Mexico City, Mexico", 19.4326, -99.1332),
    ("global_city", "Mumbai, India", 19.0760, 72.8777),
    ("global_city", "Bengaluru, India", 12.9716, 77.5946),
    ("global_city", "Bangkok, Thailand", 13.7563, 100.5018),
    ("global_city", "Shanghai, China", 31.2304, 121.4737),
    ("global_city", "Istanbul, Turkey", 41.0082, 28.9784),
    # 5. Remote / Small Rural Towns (expect Tier 2, NOT Tier 1 unless Anglosphere)
    ("remote_town", "Tsetserleg town center, Mongolia", 47.4750, 101.4542),
    ("remote_town", "Ulaanbaatar, Mongolia", 47.9184, 106.9177),
    ("remote_town", "Alice Springs, Australia", -23.6980, 133.8807),
    ("remote_town", "Ushuaia, Argentina", -54.8019, -68.3030),
    ("remote_town", "Kiruna, Sweden", 67.8558, 20.2253),
    # 6. Empty Steppe / Wilderness / Ocean Negative Controls (MUST NOT be Tier 1!)
    ("negative_wilderness", "Mongolia steppe (supermarket.taped.royal.horn)", 47.49853, 101.31074),
    ("negative_wilderness", "Empty Montana ranchland", 47.5000, -106.5000),
    ("negative_wilderness", "Nevada desert (20km from Ely)", 39.4200, -114.6500),
    ("negative_wilderness", "Sahara Desert", 23.8000, 11.2000),
    ("negative_wilderness", "Deep Amazon Rainforest", -4.5000, -63.0000),
    ("negative_wilderness", "Australian Outback", -24.5000, 129.0000),
    ("negative_wilderness", "Scottish Highlands moor (Rannoch)", 56.6500, -4.6500),
    ("negative_wilderness", "Greenland ice sheet", 72.0000, -40.0000),
    ("negative_wilderness", "Mid-Atlantic Ocean", 30.0000, -40.0000),
    ("negative_wilderness", "Point Nemo, Pacific", -48.8767, -123.3933),
]


def compute_n_lon_array() -> np.ndarray:
    n_lon = np.empty(N_LAT, dtype=np.int64)
    for z0 in range(0, N_LAT, ZONE_ROWS):
        z1 = min(N_LAT, z0 + ZONE_ROWS)
        phi = -math.pi / 2.0 + ((z0 + z1) * 0.5) * DELTA_LAT_RAD
        sin_phi = math.sin(phi)
        cos_phi = math.cos(phi)
        nu = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_phi * sin_phi)
        circ = 2.0 * math.pi * nu * cos_phi
        n_lon[z0:z1] = max(1, math.ceil(circ / CELL_SIZE_M))
    return n_lon


_N_LON_CACHE: np.ndarray | None = None
_CUM_ROWS_CACHE: np.ndarray | None = None


def get_grid_tables() -> tuple[np.ndarray, np.ndarray]:
    global _N_LON_CACHE, _CUM_ROWS_CACHE
    if _N_LON_CACHE is None:
        _N_LON_CACHE = compute_n_lon_array()
        _CUM_ROWS_CACHE = np.empty(N_LAT + 1, dtype=np.int64)
        _CUM_ROWS_CACHE[0] = 0
        np.cumsum(_N_LON_CACHE, out=_CUM_ROWS_CACHE[1:])
    return _N_LON_CACHE, _CUM_ROWS_CACHE


def lat_lon_to_row_col(lat: float, lon: float) -> tuple[int, int]:
    n_lon, _ = get_grid_tables()
    row = int(math.floor((lat + 90.0) / DELTA_LAT_DEG))
    row = max(0, min(N_LAT - 1, row))
    cols = int(n_lon[row])
    lon_norm = ((lon + 180.0) % 360.0 + 360.0) % 360.0
    col = int(math.floor(lon_norm * cols / 360.0))
    col = max(0, min(cols - 1, col))
    return row, col


def row_col_to_center_lat_lon(row: int, col: int) -> tuple[float, float]:
    n_lon, _ = get_grid_tables()
    cols = int(n_lon[row])
    lat = -90.0 + (row + 0.5) * DELTA_LAT_DEG
    lon = -180.0 + (col + 0.5) * (360.0 / cols)
    return lat, lon


def splitmix64_stream(seed: int):
    state = seed & 0xFFFFFFFFFFFFFFFF
    mask64 = 0xFFFFFFFFFFFFFFFF
    while True:
        state = (state + 0x9E3779B97F4A7C15) & mask64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        yield (z ^ (z >> 31)) & mask64


class FWMKMask:
    """Fast Python reader for FWMK v3 (3-tier) and v4 (4-tier) spatial masks."""

    def __init__(self, path_or_bytes: Path | bytes):
        raw = path_or_bytes.read_bytes() if isinstance(path_or_bytes, Path) else path_or_bytes
        self.raw_bytes = len(raw)
        magic, version, tile_size, n_bands, total_runs, num_tiers = struct.unpack_from("<4sIIIII", raw, 0)
        if magic != b"FWMK" or version not in (3, 4):
            raise ValueError(f"Unsupported FWMK mask: magic={magic!r}, version={version}")
        self.version = version
        self.tile_size = tile_size
        self.tile_shift = int(round(math.log2(tile_size)))
        assert (1 << self.tile_shift) == tile_size, f"tile_size must be power of 2, got {tile_size}"
        self.n_bands = n_bands
        self.total_runs = total_runs
        self.num_tiers = num_tiers or (4 if version == 4 else 3)

        if self.num_tiers == 4:
            self.code_to_tier = {3: 1, 2: 2, 1: 3, 0: 4}
            self.tier_to_code = {1: 3, 2: 2, 3: 1, 4: 0}
            self.code_lut = np.array([4, 3, 2, 1], dtype=np.uint8)
        else:
            self.code_to_tier = {2: 1, 1: 2, 0: 3}
            self.tier_to_code = {1: 2, 2: 1, 3: 0}
            self.code_lut = np.array([3, 2, 1, 1], dtype=np.uint8)

        off = 24
        cum_len = (n_bands + 1) * self.num_tiers
        self.cum_counts = np.frombuffer(raw, dtype="<u8", count=cum_len, offset=off).reshape(n_bands + 1, self.num_tiers)
        off += cum_len * 8

        self.run_offsets = np.frombuffer(raw, dtype="<u4", count=n_bands + 1, offset=off)
        off += (n_bands + 1) * 4

        self.runs = np.frombuffer(raw, dtype="<u2", count=total_runs, offset=off)
        self.tier_totals = {t: int(self.cum_counts[n_bands, t - 1]) for t in range(1, self.num_tiers + 1)}
        self._band_cache: dict[int, np.ndarray] = {}

    def get_band_codes(self, band: int) -> np.ndarray:
        arr = self._band_cache.get(band)
        if arr is not None:
            return arr
        s = int(self.run_offsets[band])
        e = int(self.run_offsets[band + 1])
        words = self.runs[s:e]
        codes = (words >> 14).astype(np.uint8)
        lens = (words & 0x3FFF).astype(np.int32)
        arr = np.repeat(codes, lens)
        self._band_cache[band] = arr
        return arr

    def get_tier_at_lat_lon(self, lat: float, lon: float) -> int:
        row, col = lat_lon_to_row_col(lat, lon)
        band = row >> self.tile_shift
        tile = col >> self.tile_shift
        codes = self.get_band_codes(band)
        return self.code_to_tier[int(codes[tile])]

    def get_tiers_batch(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Vectorized tier lookup for millions of (lat, lon) points in <0.5s."""
        n_lon, _ = get_grid_tables()
        rows = np.clip(np.floor((lats + 90.0) / DELTA_LAT_DEG).astype(np.int64), 0, N_LAT - 1)
        cols_per_row = n_lon[rows]
        lon_norm = np.mod(lons + 180.0, 360.0)
        cols = np.clip(np.floor(lon_norm * cols_per_row / 360.0).astype(np.int64), 0, cols_per_row - 1)
        bands = rows >> self.tile_shift
        tiles = cols >> self.tile_shift

        out = np.empty(len(lats), dtype=np.uint8)
        order = np.argsort(bands, kind="mergesort")
        s_bands = bands[order]
        s_tiles = tiles[order]
        uniq, start_idx = np.unique(s_bands, return_index=True)
        end_idx = np.append(start_idx[1:], len(s_bands))
        lut = self.code_lut
        for b, si, ei in zip(uniq, start_idx, end_idx):
            bc = self.get_band_codes(int(b))
            out[order[si:ei]] = lut[bc[s_tiles[si:ei]]]
        return out

    def tier_rank_to_row_col(self, tier: int, rank: int) -> tuple[int, int]:
        slot = tier - 1
        col_cum = self.cum_counts[:, slot]
        band = int(np.searchsorted(col_cum, rank, side="right")) - 1
        band = max(0, min(self.n_bands - 1, band))

        r0 = band << self.tile_shift
        n_lon, _ = get_grid_tables()
        cols = int(n_lon[r0])
        target_code = self.tier_to_code[tier]

        s = int(self.run_offsets[band])
        e = int(self.run_offsets[band + 1])
        intervals: list[tuple[int, int]] = []
        tile_pos = 0
        per_row = 0
        for word in self.runs[s:e]:
            w = int(word)
            c = w >> 14
            ln = w & 0x3FFF
            if c == target_code:
                cs = tile_pos << self.tile_shift
                if cs < cols:
                    ce = min(cols, (tile_pos + ln) << self.tile_shift)
                    intervals.append((cs, ce))
                    per_row += ce - cs
            tile_pos += ln

        in_band = rank - int(col_cum[band])
        row_off = in_band // per_row
        rem_col = in_band - row_off * per_row
        row = r0 + row_off

        for cs, ce in intervals:
            seg = ce - cs
            if rem_col < seg:
                return row, cs + rem_col
            rem_col -= seg
        raise RuntimeError(f"Unreachable tier_rank_to_row_col failure: tier={tier}, rank={rank}")

    def sample_tier(self, tier: int, count: int = 1000, seed: int | None = None) -> list[dict]:
        total = self.tier_totals[tier]
        if total == 0:
            return []
        rng = splitmix64_stream(SEED_TIER[tier] if seed is None else seed)
        seen: set[int] = set()
        pts: list[dict] = []
        while len(pts) < count and len(seen) < total:
            rank = next(rng) % total
            if rank in seen:
                continue
            seen.add(rank)
            row, col = self.tier_rank_to_row_col(tier, rank)
            lat, lon = row_col_to_center_lat_lon(row, col)
            pts.append({"rank": rank, "row": row, "col": col, "lat": lat, "lon": lon})
        return pts


def lonlat_to_3857(lon: float, lat: float) -> tuple[float, float]:
    lat_c = max(-85.05112878, min(85.05112878, lat))
    x = lon * MERC_MAX / 180.0
    y = math.log(math.tan((90.0 + lat_c) * math.pi / 360.0)) * MERC_MAX / math.pi
    return x, y


def merc_to_lonlat(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lons = x * (180.0 / MERC_MAX)
    lats = np.degrees(2.0 * np.arctan(np.exp(y * (math.pi / MERC_MAX))) - math.pi / 2.0)
    return lons, lats


def point_in_wkb_polygon(x: float, y: float, blob: bytes) -> bool:
    """Exact ray-casting point-in-polygon check on a GeoPackage WKB Polygon (EPSG:3857)."""
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_sizes = (0, 32, 48, 48, 64)
    wkb_off = 8 + env_sizes[env_ind]
    bo = "<" if blob[wkb_off] == 1 else ">"
    gtype, nrings = struct.unpack_from(bo + "II", blob, wkb_off + 1)
    if gtype != 3 or nrings < 1:
        return True  # Fallback if unexpected geometry type
    npts = struct.unpack_from(bo + "I", blob, wkb_off + 9)[0]
    coords = struct.unpack_from(bo + f"{npts * 2}d", blob, wkb_off + 13)
    inside = False
    for i in range(npts - 1):
        x0, y0 = coords[2 * i], coords[2 * i + 1]
        x1, y1 = coords[2 * (i + 1)], coords[2 * (i + 1) + 1]
        if (y0 > y) != (y1 > y):
            x_int = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < x_int:
                inside = not inside
    return inside


def _extract_iso_a2(props: dict) -> str:
    for key in ("ISO_A2_EH", "ISO_A2"):
        val = str(props.get(key) or "").strip().upper()
        if len(val) == 2 and val.isalpha() and val != "-99":
            return val
    sov = str(props.get("SOV_A3") or "").upper()
    fallback = {"FRA": "FR", "NOR": "NO", "GBR": "GB", "USA": "US", "AUS": "AU", "NZL": "NZ", "CAN": "CA"}
    return fallback.get(sov, "--")


def _rasterize_countries_grid(geojson_path: Path, cache_path: Path, step_deg: float = 0.05) -> tuple[np.ndarray, list[dict]]:
    """Scanline-rasterize Natural Earth 10m Admin-0 Countries onto a 0.05° (~5.5km) global grid (~14MB cached)."""
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists():
        grid = np.load(cache_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return grid, meta

    print(f"Building cached 0.05° country raster from {geojson_path.name} (one-time ~4s)...")
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    n_rows = int(round(180.0 / step_deg))  # 3600
    n_cols = int(round(360.0 / step_deg))  # 7200
    grid = np.zeros((n_rows, n_cols), dtype=np.uint16)
    meta: list[dict] = [{"iso": "--", "name": "Ocean / Unclaimed"}]

    for feat in data["features"]:
        props = feat.get("properties") or {}
        iso = _extract_iso_a2(props)
        name = str(props.get("ADMIN") or props.get("NAME") or iso)
        cid = len(meta)
        meta.append({"iso": iso, "name": name})

        geom = feat.get("geometry")
        if not geom:
            continue
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else (geom["coordinates"] if geom["type"] == "MultiPolygon" else [])
        row_xs: dict[int, list[float]] = {}
        for poly in polys:
            for ring in poly:
                if len(ring) < 3:
                    continue
                for i in range(len(ring) - 1):
                    x0, y0 = ring[i][0], ring[i][1]
                    x1, y1 = ring[i + 1][0], ring[i + 1][1]
                    if y0 == y1:
                        continue
                    ymin, ymax = (y0, y1) if y0 < y1 else (y1, y0)
                    r_lo = max(0, int(math.floor((ymin + 90.0) / step_deg)))
                    r_hi = min(n_rows - 1, int(math.ceil((ymax + 90.0) / step_deg)))
                    inv_dy = 1.0 / (y1 - y0)
                    dx = x1 - x0
                    for r in range(r_lo, r_hi + 1):
                        y = -90.0 + (r + 0.5) * step_deg
                        if ymin <= y < ymax:
                            x = x0 + (y - y0) * inv_dy * dx
                            row_xs.setdefault(r, []).append(x)
        for r, xs in row_xs.items():
            if len(xs) < 2:
                continue
            xs.sort()
            for j in range(0, len(xs) - 1, 2):
                c0 = max(0, min(n_cols - 1, int(math.floor((xs[j] + 180.0) / step_deg))))
                c1 = max(0, min(n_cols - 1, int(math.floor((xs[j + 1] + 180.0) / step_deg))))
                if c1 >= c0:
                    grid[r, c0 : c1 + 1] = cid

    np.save(cache_path, grid)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return grid, meta


def _rasterize_binary_geojson_grid(geojson_path: Path, cache_path: Path, step_deg: float = 0.02) -> np.ndarray:
    """Scanline-rasterize polygons (e.g., ne_10m_urban_areas) onto a 0.02° (~2.2km) bitmask (~16MB packed or ~160MB uint8)."""
    if cache_path.exists():
        return np.load(cache_path)

    print(f"Building cached {step_deg}° raster from {geojson_path.name} (one-time ~5s)...")
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    n_rows = int(round(180.0 / step_deg))
    n_cols = int(round(360.0 / step_deg))
    grid = np.zeros((n_rows, n_cols), dtype=np.uint8)
    row_xs: dict[int, list[float]] = {}

    for feat in data["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else (geom["coordinates"] if geom["type"] == "MultiPolygon" else [])
        for poly in polys:
            for ring in poly:
                if len(ring) < 3:
                    continue
                for i in range(len(ring) - 1):
                    x0, y0 = ring[i][0], ring[i][1]
                    x1, y1 = ring[i + 1][0], ring[i + 1][1]
                    if y0 == y1:
                        continue
                    ymin, ymax = (y0, y1) if y0 < y1 else (y1, y0)
                    r_lo = max(0, int(math.floor((ymin + 90.0) / step_deg)))
                    r_hi = min(n_rows - 1, int(math.ceil((ymax + 90.0) / step_deg)))
                    inv_dy = 1.0 / (y1 - y0)
                    dx = x1 - x0
                    for r in range(r_lo, r_hi + 1):
                        y = -90.0 + (r + 0.5) * step_deg
                        if ymin <= y < ymax:
                            row_xs.setdefault(r, []).append(x0 + (y - y0) * inv_dy * dx)

    for r, xs in row_xs.items():
        if len(xs) < 2:
            continue
        xs.sort()
        for j in range(0, len(xs) - 1, 2):
            c0 = max(0, min(n_cols - 1, int(math.floor((xs[j] + 180.0) / step_deg))))
            c1 = max(0, min(n_cols - 1, int(math.floor((xs[j + 1] + 180.0) / step_deg))))
            if c1 >= c0:
                grid[r, c0 : c1 + 1] = 1

    np.save(cache_path, grid)
    return grid


class SpatialGroundTruth:
    """Offline ground-truth evaluator fusing Kontur OSM-pop, GeoNames cities500, NE 10m urban & countries."""

    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.cache_dir = cache_dir
        self.gpkg_path = cache_dir / "kontur_population_r6.gpkg"
        self.con = sqlite3.connect(str(self.gpkg_path))

        # 1. Country raster (0.05°)
        self.country_step = 0.05
        self.country_grid, self.country_meta = _rasterize_countries_grid(
            cache_dir / "ne_10m_admin_0_countries.geojson",
            cache_dir / "countries_005deg.npy",
            step_deg=self.country_step,
        )
        self.iso_by_cid = [m["iso"] for m in self.country_meta]
        self.name_by_cid = [m["name"] for m in self.country_meta]
        self.eng_pct_by_cid = np.array([country_english_pct(m["iso"]) for m in self.country_meta], dtype=np.float32)
        self.is_e1_by_cid = np.array([country_english_group(m["iso"]) == "E1_ANGLOSPHERE" for m in self.country_meta], dtype=np.bool_)

        # 2. Urban 10m raster (0.02° ~ 2.2 km)
        self.urban_step = 0.02
        self.urban_grid = _rasterize_binary_geojson_grid(
            cache_dir / "ne_10m_urban_areas.geojson",
            cache_dir / "urban10m_002deg.npy",
            step_deg=self.urban_step,
        )

        # 3. GeoNames cities500 (237,848 settlements) -> 3D ECEF unit-sphere KDTree
        self.city_names: list[str] = []
        self.city_countries: list[str] = []
        self.city_pops: list[int] = []
        c_lats: list[float] = []
        c_lons: list[float] = []
        with open(cache_dir / "cities500.txt", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split("\t")
                if len(parts) < 15:
                    continue
                self.city_names.append(parts[1])
                c_lats.append(float(parts[4]))
                c_lons.append(float(parts[5]))
                self.city_countries.append(parts[8])
                self.city_pops.append(int(parts[14]) if parts[14].isdigit() else 0)

        lat_r = np.radians(np.array(c_lats, dtype=np.float64))
        lon_r = np.radians(np.array(c_lons, dtype=np.float64))
        cos_l = np.cos(lat_r)
        xyz = np.column_stack((cos_l * np.cos(lon_r), cos_l * np.sin(lon_r), np.sin(lat_r)))
        self.city_tree = cKDTree(xyz)
        self.city_pops_arr = np.array(self.city_pops, dtype=np.int64)

        # 4. Cached Kontur hexagon centroids + population for instant exact global population integration
        hex_cache = cache_dir / "kontur_r6_centroids.npz"
        if hex_cache.exists():
            z = np.load(hex_cache)
            self.hex_lats = z["lats"]
            self.hex_lons = z["lons"]
            self.hex_pops = z["pops"]
            self.hex_cids = z["cids"]
        else:
            print("Caching 2.02M Kontur r6 centroids for instant global pop integration (one-time ~3s)...")
            rows = self.con.execute(
                "SELECT (r.minx + r.maxx) * 0.5, (r.miny + r.maxy) * 0.5, p.population "
                "FROM rtree_population_geom r JOIN population p ON p.fid = r.id"
            ).fetchall()
            arr = np.array(rows, dtype=np.float64)
            lons, lats = merc_to_lonlat(arr[:, 0], arr[:, 1])
            self.hex_lats = lats.astype(np.float32)
            self.hex_lons = lons.astype(np.float32)
            self.hex_pops = arr[:, 2].astype(np.float32)
            self.hex_cids = self.lookup_country_ids(self.hex_lats, self.hex_lons)
            np.savez(hex_cache, lats=self.hex_lats, lons=self.hex_lons, pops=self.hex_pops, cids=self.hex_cids)

        self.total_world_pop = float(self.hex_pops.sum())
        self.total_eng_pop = float((self.hex_pops * self.eng_pct_by_cid[self.hex_cids]).sum())
        self.total_e1_pop = float(self.hex_pops[self.is_e1_by_cid[self.hex_cids]].sum())

    def lookup_country_ids(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        nr, nc = self.country_grid.shape
        r = np.clip(np.floor((lats + 90.0) / self.country_step).astype(np.int32), 0, nr - 1)
        c = np.clip(np.floor((np.mod(lons + 180.0, 360.0)) / self.country_step).astype(np.int32), 0, nc - 1)
        return self.country_grid[r, c]

    def lookup_urban_10m(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        nr, nc = self.urban_grid.shape
        r = np.clip(np.floor((lats + 90.0) / self.urban_step).astype(np.int32), 0, nr - 1)
        c = np.clip(np.floor((np.mod(lons + 180.0, 360.0)) / self.urban_step).astype(np.int32), 0, nc - 1)
        return self.urban_grid[r, c].astype(np.bool_)

    def lookup_kontur_pop_exact(self, lat: float, lon: float) -> float:
        x, y = lonlat_to_3857(lon, lat)
        rows = self.con.execute(
            "SELECT p.population, p.geom FROM rtree_population_geom r "
            "JOIN population p ON p.fid = r.id "
            "WHERE r.minx <= ? AND r.maxx >= ? AND r.miny <= ? AND r.maxy >= ?",
            (x, x, y, y),
        ).fetchall()
        for pop, geom in rows:
            if point_in_wkb_polygon(x, y, geom):
                return float(pop)
        return 0.0

    def evaluate_points(self, points: list[dict]) -> list[dict]:
        if not points:
            return []
        lats = np.array([p["lat"] for p in points], dtype=np.float64)
        lons = np.array([p["lon"] for p in points], dtype=np.float64)

        cids = self.lookup_country_ids(lats, lons)
        in_urban = self.lookup_urban_10m(lats, lons)

        lat_r = np.radians(lats)
        lon_r = np.radians(lons)
        cos_l = np.cos(lat_r)
        xyz = np.column_stack((cos_l * np.cos(lon_r), cos_l * np.sin(lon_r), np.sin(lat_r)))
        chord_d, idxs = self.city_tree.query(xyz, k=1)
        city_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord_d * 0.5, 0.0, 1.0))

        out: list[dict] = []
        for i, p in enumerate(points):
            pop = self.lookup_kontur_pop_exact(p["lat"], p["lon"])
            pop_km2 = pop / HEX_R6_AREA_KM2
            cid = int(cids[i])
            iso = self.iso_by_cid[cid]
            cname = self.name_by_cid[cid]
            # If coastal 4km buffer falls just outside 0.05° country polygon, fall back to nearest city < 15km
            if iso == "--" and city_km[i] <= 15.0:
                iso = self.city_countries[int(idxs[i])]
                cname = f"{iso} (coastal)"
            eng_pct = country_english_pct(iso)
            eng_grp = country_english_group(iso)
            urb = bool(in_urban[i])
            n_km = float(city_km[i])
            n_idx = int(idxs[i])

            is_urban_dense = urb or pop_km2 >= 300.0
            is_populated = is_urban_dense or pop_km2 >= 50.0 or (n_km <= 3.0 and pop >= 300.0)
            is_habited = is_populated or pop_km2 >= 5.0 or (n_km <= 8.0 and pop >= 50.0)
            is_empty_waste = (pop < 180.0) and (not urb) and (n_km > 5.0)

            out.append({
                "lat": round(p["lat"], 5),
                "lon": round(p["lon"], 5),
                "kontur_pop_hex": round(pop, 1),
                "pop_per_km2": round(pop_km2, 1),
                "in_urban_10m": urb,
                "nearest_city": self.city_names[n_idx],
                "nearest_city_pop": int(self.city_pops[n_idx]),
                "nearest_city_km": round(n_km, 2),
                "iso": iso,
                "country": cname,
                "english_pct": round(eng_pct, 3),
                "english_group": eng_grp,
                "is_urban_dense": is_urban_dense,
                "is_populated": is_populated,
                "is_habited": is_habited,
                "is_empty_waste": is_empty_waste,
            })
        return out

    def global_population_coverage(self, mask: FWMKMask) -> dict:
        tiers = mask.get_tiers_batch(self.hex_lats, self.hex_lons)
        eng_weights = self.eng_pct_by_cid[self.hex_cids]
        e1_mask = self.is_e1_by_cid[self.hex_cids]

        res = {}
        for t in range(1, mask.num_tiers + 1):
            sel = tiers == t
            w_pop = float(self.hex_pops[sel].sum())
            e_pop = float((self.hex_pops[sel] * eng_weights[sel]).sum())
            e1_pop = float(self.hex_pops[sel & e1_mask].sum())
            res[t] = {
                "world_pop": round(w_pop),
                "world_pop_pct": round(100.0 * w_pop / self.total_world_pop, 2),
                "eng_pop": round(e_pop),
                "eng_pop_pct": round(100.0 * e_pop / self.total_eng_pop, 2),
                "e1_pop": round(e1_pop),
                "e1_pop_pct": round(100.0 * e1_pop / self.total_e1_pop, 2),
            }
        return res

    def evaluate_landmarks(self, mask: FWMKMask) -> dict:
        by_cat: dict[str, list[dict]] = {}
        for cat, name, lat, lon in LANDMARK_SUITE:
            t = mask.get_tier_at_lat_lon(lat, lon)
            by_cat.setdefault(cat, []).append({"name": name, "lat": lat, "lon": lon, "tier": t})
        summary = {}
        for cat, items in by_cat.items():
            counts = Counter(x["tier"] for x in items)
            summary[cat] = {
                "total": len(items),
                "t1": counts[1],
                "t2": counts[2],
                "t3": counts[3],
                "t4": counts[4],
                "items": items,
            }
        return summary


def summarize_tier_samples(rows: list[dict], cells: int, pop_cov: dict) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "cells": cells}
    pops = np.array([r["pop_per_km2"] for r in rows], dtype=np.float64)
    dists = np.array([r["nearest_city_km"] for r in rows], dtype=np.float64)
    engs = np.array([r["english_pct"] for r in rows], dtype=np.float64)
    grps = Counter(r["english_group"] for r in rows)
    countries = Counter(r["iso"] for r in rows)

    area_km2 = cells * 16.0 / 1_000_000.0  # 1 cell = 16 m^2
    return {
        "n": n,
        "cells": cells,
        "cells_billions": round(cells / 1e9, 2),
        "area_km2": round(area_km2),
        "pct_of_earth_land": round(100.0 * area_km2 / 148_940_000.0, 2),
        "urban_dense_pct": round(100.0 * sum(r["is_urban_dense"] for r in rows) / n, 1),
        "populated_pct": round(100.0 * sum(r["is_populated"] for r in rows) / n, 1),
        "habited_pct": round(100.0 * sum(r["is_habited"] for r in rows) / n, 1),
        "empty_waste_pct": round(100.0 * sum(r["is_empty_waste"] for r in rows) / n, 1),
        "zero_pop_pct": round(100.0 * sum(r["kontur_pop_hex"] <= 0 for r in rows) / n, 1),
        "median_pop_km2": round(float(np.median(pops)), 1),
        "mean_pop_km2": round(float(np.mean(pops)), 1),
        "p90_pop_km2": round(float(np.percentile(pops, 90)), 1),
        "median_nearest_city_km": round(float(np.median(dists)), 2),
        "within_5km_city_pct": round(100.0 * float((dists <= 5.0).mean()), 1),
        "mean_english_pct": round(100.0 * float(engs.mean()), 1),
        "anglosphere_pct": round(100.0 * grps["E1_ANGLOSPHERE"] / n, 1),
        "high_english_pct": round(100.0 * (grps["E1_ANGLOSPHERE"] + grps["E2_HIGH_ENGLISH"]) / n, 1),
        "ocean_unclaimed_pct": round(100.0 * grps["OCEAN_UNCLAIMED"] / n, 1),
        "top_countries": countries.most_common(10),
        "pop_coverage": pop_cov,
        "eng_speakers_per_100B_cells_M": round((pop_cov["eng_pop"] / 1e6) / max(cells / 1e11, 1e-6), 1),
        "world_people_per_100B_cells_M": round((pop_cov["world_pop"] / 1e6) / max(cells / 1e11, 1e-6), 1),
    }


def osm_overpass_spot_check(points: list[dict], radius_m: int = 750) -> dict:
    """Query real OpenStreetMap Overpass API to verify human infrastructure presence at sample points."""
    hits = 0
    checked = 0
    errors = 0
    # Batch 10 points per Overpass union query to stay super polite & fast
    endpoint = "https://overpass-api.de/api/interpreter"
    for p in points:
        lat, lon = p["lat"], p["lon"]
        q = (
            f"[out:json][timeout:10];"
            f"(way(around:{radius_m},{lat:.5f},{lon:.5f})[\"building\"];"
            f"way(around:{radius_m},{lat:.5f},{lon:.5f})[\"highway\"~\"^(residential|living_street|tertiary|secondary|primary|trunk|motorway|unclassified|pedestrian|service)$\"];"
            f"way(around:{radius_m},{lat:.5f},{lon:.5f})[\"landuse\"~\"^(residential|commercial|industrial|retail)$\"];"
            f"node(around:{radius_m},{lat:.5f},{lon:.5f})[\"place\"~\"^(city|town|village|suburb|hamlet)$\"];);"
            f"out count;"
        )
        try:
            req = urllib.request.Request(
                endpoint,
                data=urllib.parse.urlencode({"data": q}).encode("utf-8"),
                headers={"User-Agent": "4words-spatial-audit/0.2 (+https://4words.foundation)"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            total = int(data.get("elements", [{}])[0].get("tags", {}).get("total", 0))
            checked += 1
            if total > 0:
                hits += 1
        except Exception:
            errors += 1
        time.sleep(0.35)
    return {
        "checked": checked,
        "hits": hits,
        "errors": errors,
        "osm_infra_hit_pct": round(100.0 * hits / max(1, checked), 1),
        "radius_m": radius_m,
    }


def audit_mask(
    mask_path: Path,
    gt: SpatialGroundTruth,
    *,
    label: str = "mask",
    sample_count: int = 1000,
    osm_check_n: int = 0,
) -> dict:
    t0 = time.perf_counter()
    mask = FWMKMask(mask_path)
    gz_kb = len(gzip.compress(mask_path.read_bytes(), compresslevel=6)) / 1024.0
    pop_cov = gt.global_population_coverage(mask)
    landmarks = gt.evaluate_landmarks(mask)

    tiers_report = {}
    samples_by_tier = {}
    for t in range(1, mask.num_tiers + 1):
        pts = mask.sample_tier(t, count=sample_count)
        eval_rows = gt.evaluate_points(pts)
        tiers_report[t] = summarize_tier_samples(eval_rows, mask.tier_totals[t], pop_cov[t])
        samples_by_tier[t] = eval_rows[:30]
        if osm_check_n > 0 and t in (1, 2):
            tiers_report[t]["osm_spot_check"] = osm_overpass_spot_check(eval_rows[:osm_check_n])

    return {
        "label": label,
        "mask_path": str(mask_path),
        "num_tiers": mask.num_tiers,
        "tile_size": mask.tile_size,
        "tile_km": round(mask.tile_size * 4.0 / 1000.0, 2),
        "raw_kb": round(mask.raw_bytes / 1024.0, 1),
        "gzip_kb": round(gz_kb, 1),
        "total_runs": mask.total_runs,
        "sample_count_per_tier": sample_count,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tiers": tiers_report,
        "landmarks": landmarks,
        "sample_preview": samples_by_tier,
    }


def print_audit_report(report: dict) -> None:
    nt = report.get("num_tiers", 3)
    print(f"\n{'=' * 96}")
    print(
        f"SPATIAL AUDIT: {report['label']}  |  {nt} tiers  |  tile={report['tile_size']} (~{report['tile_km']}km)  |  "
        f"{report['raw_kb']:.0f} KB raw ({report['gzip_kb']:.0f} KB gz)  |  {report['total_runs']:,} RLE runs"
    )
    print(f"{'=' * 96}")
    hdr = (
        f"{'Tier':<13} | {'Cells':>8} | {'Area km2':>10} | {'Urban%':>6} | {'Pop%':>5} | "
        f"{'Waste%':>6} | {'Med/km2':>7} | {'Eng%':>5} | {'Anglo%':>6} | {'WPop%':>6} | {'EngPop%':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    names = (
        {1: "T1 Prime", 2: "T2 GlobalUrb", 3: "T3 Rural", 4: "T4 Wild/Sea"}
        if nt == 4
        else {1: "T1 Prime", 2: "T2 Rural", 3: "T3 Wild"}
    )
    for t in range(1, nt + 1):
        s = report["tiers"][t]
        pc = s["pop_coverage"]
        print(
            f"{names[t]:<13} | {s['cells_billions']:>7.1f}B | {s['area_km2']:>10,} | "
            f"{s['urban_dense_pct']:>5.1f}% | {s['populated_pct']:>4.1f}% | "
            f"{s['empty_waste_pct']:>5.1f}% | {s['median_pop_km2']:>7.1f} | "
            f"{s['mean_english_pct']:>4.1f}% | {s['anglosphere_pct']:>5.1f}% | "
            f"{pc['world_pop_pct']:>5.1f}% | {pc['eng_pop_pct']:>6.1f}%"
        )

    t1 = report["tiers"][1]
    print(f"\n  Tier 1 Top Countries: {', '.join(f'{c}({n/10:.1f}%)' for c, n in t1['top_countries'][:10])}")
    print(
        f"  Tier 1 Efficiency   : {t1['world_people_per_100B_cells_M']:.0f}M people / 100B cells  |  "
        f"{t1['eng_speakers_per_100B_cells_M']:.0f}M English speakers / 100B cells  |  "
        f"Anglosphere Pop in T1: {t1['pop_coverage']['e1_pop_pct']:.1f}%"
    )
    if "osm_spot_check" in t1:
        oc = t1["osm_spot_check"]
        print(f"  Live OSM Overpass   : Tier 1 = {oc['osm_infra_hit_pct']:.1f}% ({oc['hits']}/{oc['checked']} within {oc['radius_m']}m)")

    print("\n  Landmark Recall:")
    for cat, st in report["landmarks"].items():
        if nt == 4:
            print(
                f"    {cat:<20s}: T1={st['t1']:>2}/{st['total']:<2}  T2={st['t2']:>2}/{st['total']:<2}  "
                f"T3={st['t3']:>2}/{st['total']:<2}  T4={st['t4']:>2}/{st['total']:<2}"
            )
        else:
            print(f"    {cat:<20s}: T1={st['t1']:>2}/{st['total']:<2}  T2={st['t2']:>2}/{st['total']:<2}  T3={st['t3']:>2}/{st['total']:<2}")

    print("\n  Random 12 Tier 1 Samples (what clicking 'Random populated' actually gives):")
    for idx, row in enumerate(report["sample_preview"][1][:12], 1):
        tag = "WASTE" if row["is_empty_waste"] else ("URBAN" if row["is_urban_dense"] else ("POP  " if row["is_populated"] else "RURAL"))
        print(
            f"    {idx:>2}. [{tag}] {row['iso']:<2} ({row['lat']:>7.3f}, {row['lon']:>8.3f})  "
            f"pop={row['pop_per_km2']:>6.1f}/km2  near={row['nearest_city']} ({row['nearest_city_km']:.1f}km)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="1,000-random-per-tier spatial mask audit")
    parser.add_argument("--mask", type=Path, default=DEFAULT_MASK)
    parser.add_argument("--label", type=str, default="v0.2-current")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--osm-check", type=int, default=0, help="Optional live Overpass check count per tier")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    gt = SpatialGroundTruth()
    rep = audit_mask(args.mask, gt, label=args.label, sample_count=args.samples, osm_check_n=args.osm_check)
    print_audit_report(rep)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved audit JSON to {args.out}")


if __name__ == "__main__":
    main()
