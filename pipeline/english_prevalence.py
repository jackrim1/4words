"""Empirical country-level English speaker prevalence (L1 + L2) for 4words spatial analysis.

Sources: National censuses (US/UK/CA/AU/NZ/IE/SG), Eurobarometer 540 (2024),
EF English Proficiency Index (2024), and Ethnologue L1+L2 speaker estimates.

Used BOTH to:
  1. Audit the English-speaker coverage & relevance of any spatial tier mask
     (1,000-random-per-tier spatial benchmark).
  2. Experiment with English-priority spatial masks where English-speaking and
     high-English-proficiency settlements receive tighter/richer Tier 1 coverage
     while keeping Tier 1 dramatically smaller than naive global 30 km disks.
"""

from __future__ import annotations

# Core Anglosphere (majority native / primary official English)
E1_CORE_CODES: set[str] = {
    "US", "GB", "CA", "AU", "NZ", "IE", "SG", "MT",
    "JM", "TT", "BB", "BS", "BZ", "GY", "AG", "DM", "GD", "KN", "LC", "VC",
    "BM", "KY", "VG", "VI", "AI", "TC", "MS", "GI", "GG", "JE", "IM", "FK",
    "SH", "AS", "GU", "MP", "PR",
}

# Estimated share of total population speaking English (L1 + L2, [0.0, 1.0])
ENGLISH_PREVALENCE: dict[str, float] = {
    # Core Anglosphere
    "GB": 0.98, "IE": 0.98, "AU": 0.97, "NZ": 0.97, "US": 0.96, "CA": 0.87,
    "SG": 0.85, "MT": 0.89, "JM": 0.95, "TT": 0.95, "BB": 0.98, "BS": 0.95,
    "BZ": 0.82, "GY": 0.92, "AG": 0.95, "DM": 0.90, "GD": 0.95, "KN": 0.95,
    "LC": 0.85, "VC": 0.95, "BM": 0.98, "KY": 0.96, "VG": 0.96, "VI": 0.95,
    "AI": 0.96, "TC": 0.95, "MS": 0.96, "GI": 0.96, "GG": 0.98, "JE": 0.98,
    "IM": 0.98, "FK": 0.98, "SH": 0.98, "AS": 0.85, "GU": 0.90, "MP": 0.85,
    "PR": 0.52,
    # Very High & High English Proficiency (Europe, Nordics, Asia-Pacific, Middle East, Africa)
    "NL": 0.91, "NO": 0.90, "SE": 0.89, "DK": 0.86, "IS": 0.88, "CY": 0.76,
    "AT": 0.73, "FI": 0.70, "LU": 0.66, "DE": 0.62, "CH": 0.61, "BE": 0.60,
    "HR": 0.60, "SI": 0.60, "EE": 0.58, "GR": 0.56, "PT": 0.55, "HK": 0.54,
    "PH": 0.64, "MY": 0.60, "IL": 0.62, "AE": 0.75, "QA": 0.68, "BH": 0.62,
    "KW": 0.55, "FJ": 0.78, "MU": 0.65, "SC": 0.65, "ZA": 0.48, "NG": 0.53,
    "KE": 0.45, "GH": 0.48, "BW": 0.50, "NA": 0.45, "ZW": 0.45, "ZM": 0.40,
    "UG": 0.35, "LR": 0.60, "SL": 0.45, "CM": 0.35, "PG": 0.40, "SB": 0.35,
    "VU": 0.45, "WS": 0.55, "TO": 0.50,
    # Moderate European & Global English Proficiency
    "LV": 0.50, "LT": 0.48, "PL": 0.46, "RO": 0.42, "CZ": 0.40, "SK": 0.40,
    "BG": 0.38, "HU": 0.36, "RS": 0.42, "BA": 0.35, "ME": 0.38, "MK": 0.36,
    "AL": 0.35, "FR": 0.39, "ES": 0.35, "IT": 0.34, "UA": 0.22, "GE": 0.25,
    "AM": 0.22, "TR": 0.19, "RU": 0.06, "BY": 0.08,
    # South, East & Southeast Asia
    "IN": 0.15, "PK": 0.14, "LK": 0.24, "BD": 0.12, "NP": 0.15, "BN": 0.65,
    "KR": 0.18, "TW": 0.20, "JP": 0.12, "TH": 0.14, "VN": 0.12, "ID": 0.10,
    "KH": 0.08, "MM": 0.06, "LA": 0.05, "CN": 0.02, "MN": 0.04, "KP": 0.01,
    # Middle East & North Africa
    "LB": 0.40, "JO": 0.35, "OM": 0.32, "SA": 0.25, "EG": 0.20, "TN": 0.16,
    "MA": 0.14, "DZ": 0.08, "IQ": 0.12, "IR": 0.10, "SY": 0.08, "YE": 0.05,
    "LY": 0.08,
    # Latin America
    "CR": 0.22, "PA": 0.20, "AR": 0.18, "CL": 0.16, "UY": 0.16, "MX": 0.14,
    "CO": 0.10, "PE": 0.10, "EC": 0.09, "DO": 0.14, "HN": 0.10, "SV": 0.10,
    "GT": 0.08, "NI": 0.08, "VE": 0.08, "BO": 0.07, "PY": 0.07, "CU": 0.09,
    "BR": 0.05, "HT": 0.05,
    # Central Asia
    "KZ": 0.12, "UZ": 0.06, "KG": 0.06, "TJ": 0.04, "TM": 0.03, "AF": 0.05,
    "AZ": 0.10,
}

DEFAULT_ENGLISH_PCT = 0.08


def country_english_pct(iso_a2: str | None) -> float:
    if not iso_a2 or iso_a2 == "--":
        return 0.0
    return ENGLISH_PREVALENCE.get(iso_a2.upper(), DEFAULT_ENGLISH_PCT)


def country_english_group(iso_a2: str | None) -> str:
    if not iso_a2 or iso_a2 == "--":
        return "OCEAN_UNCLAIMED"
    code = iso_a2.upper()
    if code in E1_CORE_CODES:
        return "E1_ANGLOSPHERE"
    if country_english_pct(code) >= 0.45:
        return "E2_HIGH_ENGLISH"
    return "E3_REST_OF_WORLD"
