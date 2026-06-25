#!/usr/bin/env python3
"""
Historical first-derivative estimate of European gas demand vs. heating degree days.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Heating-season months: Oct–Apr
HEATING_MONTHS = [10, 11, 12, 1, 2, 3, 4]

# Default country basket: major European gas markets plus the UK
MAJOR_EUROPE_UK_BASKET = ["DE", "FR", "IT", "NL", "ES", "PL", "UK"]
BASKET_LABEL = "Major Europe + UK basket"
EU27_GEO = "EU27_2020"
UK_MISSING_WARNING = (
    "UK missing from Eurostat data. Add UK DESNZ Energy Trends gas and weather "
    "data manually for a full Britain-inclusive estimate."
)

HDD_DATASET = "nrg_chdd_m"
GAS_DATASET = "nrg_cb_gasm"

CASE_STUDY_COOLING_C = [0.32, 0.57, 1.39, 2.73, 5.00, 10.00]

CLEAN_OUTPUT_BASKET = "clean_hdd_gas_monthly_major_europe_uk.csv"
RESULTS_OUTPUT_BASKET = "cooling_to_gas_demand_results_major_europe_uk.csv"
CLEAN_OUTPUT_EU27 = "clean_hdd_gas_monthly.csv"
RESULTS_OUTPUT_EU27 = "cooling_to_gas_demand_results.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate the historical first derivative of European gas demand "
            "with respect to colder weather (heating degree days)."
        )
    )
    parser.add_argument(
        "--hdd-csv",
        type=Path,
        default=None,
        help="Optional path to manually downloaded HDD CSV (nrg_chdd_m).",
    )
    parser.add_argument(
        "--gas-csv",
        type=Path,
        default=None,
        help="Optional path to manually downloaded gas CSV (nrg_cb_gasm).",
    )
    parser.add_argument(
        "--use-eu27",
        action="store_true",
        help="Use the EU27_2020 Eurostat aggregate instead of the major Europe + UK basket.",
    )
    return parser.parse_args()


def _is_time_column(col: str) -> bool:
    """True for Eurostat wide-format monthly columns like '2008-01'."""
    return len(col) == 7 and col[4] == "-" and col[:4].isdigit() and col[5:7].isdigit()


def melt_eurostat_wide(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Convert a wide Eurostat dataframe to long monthly records."""
    id_cols = [c for c in df.columns if not _is_time_column(str(c))]
    time_cols = [c for c in df.columns if _is_time_column(str(c))]
    long = df.melt(id_vars=id_cols, value_vars=time_cols, var_name="date", value_name=value_name)
    long["date"] = pd.to_datetime(long["date"], format="%Y-%m")
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")
    return long


def load_hdd_from_eurostat() -> pd.DataFrame:
    import eurostat

    df = eurostat.get_data_df(HDD_DATASET, filter_pars={"indic_nrg": "HDD"}, verbose=True)
    return melt_eurostat_wide(df, "heating_degree_days")


def load_gas_from_eurostat() -> pd.DataFrame:
    import eurostat

    df = eurostat.get_data_df(
        GAS_DATASET,
        filter_pars={"nrg_bal": "IC_CAL_MG", "unit": "TJ_GCV"},
        verbose=True,
    )
    return melt_eurostat_wide(df, "gas_demand")


def _normalize_geo_column(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize geo column name after CSV/API import."""
    for candidate in ("geo", "GEO", "geo\\TIME_PERIOD"):
        if candidate in df.columns:
            df = df.rename(columns={candidate: "geo"})
            break
    return df


def load_hdd_from_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _normalize_geo_column(df)

    if "heating_degree_days" in df.columns and "date" in df.columns:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        out["heating_degree_days"] = pd.to_numeric(out["heating_degree_days"], errors="coerce")
        return out[["geo", "date", "heating_degree_days"]]

    if "indic_nrg" in df.columns:
        df = df[df["indic_nrg"] == "HDD"]

    if any(_is_time_column(str(c)) for c in df.columns):
        return melt_eurostat_wide(df, "heating_degree_days")

    raise ValueError(f"Unrecognized HDD CSV format: {path}")


def load_gas_from_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _normalize_geo_column(df)

    if "gas_demand" in df.columns and "date" in df.columns:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])
        out["gas_demand"] = pd.to_numeric(out["gas_demand"], errors="coerce")
        return out[["geo", "date", "gas_demand"]]

    if "nrg_bal" in df.columns:
        df = df[df["nrg_bal"] == "IC_CAL_MG"]
    if "unit" in df.columns:
        df = df[df["unit"] == "TJ_GCV"]

    if any(_is_time_column(str(c)) for c in df.columns):
        return melt_eurostat_wide(df, "gas_demand")

    raise ValueError(f"Unrecognized gas CSV format: {path}")


def _warn_if_uk_missing(hdd: pd.DataFrame, gas: pd.DataFrame) -> None:
    """Warn when UK is absent from either Eurostat series."""
    hdd_geos = set(hdd["geo"])
    gas_geos = set(gas["geo"])
    if "UK" not in hdd_geos or "UK" not in gas_geos:
        print(f"WARNING: {UK_MISSING_WARNING}")


def select_eu27_geography(
    hdd: pd.DataFrame, gas: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Use the EU27_2020 aggregate when explicitly requested."""
    hdd = _normalize_geo_column(hdd)
    gas = _normalize_geo_column(gas)

    if EU27_GEO not in set(hdd["geo"]) or EU27_GEO not in set(gas["geo"]):
        raise ValueError(f"{EU27_GEO} aggregate not found in both datasets.")

    hdd_sel = hdd[hdd["geo"] == EU27_GEO][["date", "heating_degree_days"]].copy()
    gas_sel = gas[gas["geo"] == EU27_GEO][["date", "gas_demand"]].copy()
    return hdd_sel, gas_sel, EU27_GEO, "EU27 aggregate"


def select_major_europe_uk_basket(
    hdd: pd.DataFrame, gas: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """
    Build a custom basket from major European gas markets plus the UK.

    Gas demand is summed across countries by month. HDD is a simple cross-country
    average (an approximation; a gas-demand- or population-weighted average would
    be preferable but is not implemented here).
    """
    hdd = _normalize_geo_column(hdd)
    gas = _normalize_geo_column(gas)

    _warn_if_uk_missing(hdd, gas)

    available = sorted(set(hdd["geo"]) & set(gas["geo"]) & set(MAJOR_EUROPE_UK_BASKET))
    if not available:
        raise ValueError(
            "No overlapping countries found in the major Europe + UK basket "
            f"({', '.join(MAJOR_EUROPE_UK_BASKET)})."
        )

    country_panel = pd.merge(
        hdd[hdd["geo"].isin(available)][["geo", "date", "heating_degree_days"]],
        gas[gas["geo"].isin(available)][["geo", "date", "gas_demand"]],
        on=["geo", "date"],
        how="inner",
    ).dropna(subset=["heating_degree_days", "gas_demand"])

    aggregated = (
        country_panel.groupby("date", as_index=False)
        .agg(
            heating_degree_days=("heating_degree_days", "mean"),
            gas_demand=("gas_demand", "sum"),
        )
    )

    countries_note = ", ".join(available)
    hdd_method = (
        f"simple cross-country average across {countries_note} "
        "(approximation; not gas- or population-weighted)"
    )
    return aggregated[["date", "heating_degree_days"]], aggregated[["date", "gas_demand"]], BASKET_LABEL, hdd_method


def build_monthly_panel(
    hdd: pd.DataFrame, gas: pd.DataFrame, use_eu27: bool = False
) -> tuple[pd.DataFrame, str]:
    """Align geographies/months and keep heating-season observations only."""
    if use_eu27:
        hdd_sel, gas_sel, geo_label, hdd_method = select_eu27_geography(hdd, gas)
    else:
        hdd_sel, gas_sel, geo_label, hdd_method = select_major_europe_uk_basket(hdd, gas)

    merged = pd.merge(hdd_sel, gas_sel, on="date", how="inner")
    merged = merged[merged["date"].dt.month.isin(HEATING_MONTHS)]
    merged = merged.dropna(subset=["heating_degree_days", "gas_demand"])
    merged = merged.sort_values("date").reset_index(drop=True)
    merged["geo"] = geo_label
    merged["hdd_method"] = hdd_method
    return merged[["date", "heating_degree_days", "gas_demand", "geo", "hdd_method"]], hdd_method


def compute_summary_stats(series: pd.Series) -> dict[str, float]:
    return {
        "mean": float(series.mean()),
        "variance": float(series.var(ddof=1)),
        "std": float(series.std(ddof=1)),
    }


def estimate_beta(hdd: pd.Series, demand: pd.Series) -> float:
    """Historical first derivative dD/dHDD via Cov(HDD, Demand) / Var(HDD)."""
    cov = np.cov(hdd, demand, ddof=1)[0, 1]
    var_hdd = np.var(hdd, ddof=1)
    if var_hdd == 0:
        raise ValueError("HDD variance is zero; cannot estimate slope.")
    return float(cov / var_hdd)


def cooling_to_hdd(cooling_c: float, days: float = 30.0) -> float:
    """Convert a monthly temperature cooling shock (°C) into additional HDD."""
    return cooling_c * days


def build_results_table(
    cooling_values_c: list[float],
    beta: float,
    mean_winter_gas_demand: float,
) -> pd.DataFrame:
    rows = []
    for cooling in cooling_values_c:
        additional_hdd = cooling_to_hdd(cooling)
        demand_increase = additional_hdd * beta
        percent_increase = demand_increase / mean_winter_gas_demand * 100.0
        rows.append(
            {
                "Cooling shock (°C)": cooling,
                "Additional HDD": additional_hdd,
                "Demand increase": demand_increase,
                "Percent increase in winter gas demand": percent_increase,
            }
        )
    return pd.DataFrame(rows)


def print_summary(
    geo_label: str,
    hdd_method: str,
    hdd_stats: dict[str, float],
    gas_stats: dict[str, float],
    correlation: float,
    beta: float,
    mean_winter_gas_demand: float,
    demand_increase_01c: float,
    percent_increase_01c: float,
) -> None:
    print("=" * 72)
    print("Historical gas demand response to colder weather (heating season)")
    print("=" * 72)
    print(f"Geography used: {geo_label}")
    print(f"HDD aggregation: {hdd_method}")
    print(f"Heating months: {HEATING_MONTHS}")
    print()
    print("Summary statistics:")
    print(f"  Mean HDD:                 {hdd_stats['mean']:,.2f}")
    print(f"  Variance HDD:             {hdd_stats['variance']:,.2f}")
    print(f"  Std dev HDD:              {hdd_stats['std']:,.2f}")
    print(f"  Mean gas demand (TJ):     {gas_stats['mean']:,.2f}")
    print(f"  Variance gas demand:      {gas_stats['variance']:,.2e}")
    print(f"  Std dev gas demand:       {gas_stats['std']:,.2f}")
    print(f"  Correlation(HDD, demand): {correlation:,.4f}")
    print()
    print("Historical first-derivative estimate (simple Cov/Var slope):")
    print(f"  dD/dHDD (beta):           {beta:,.2f} TJ per HDD")
    print()
    print("Impact of 0.1°C monthly cooling (≈ 3 additional HDD):")
    print(f"  Demand increase:          {demand_increase_01c:,.2f} TJ")
    print(f"  Percent of mean winter demand: {percent_increase_01c:,.4f}%")
    print("=" * 72)


def main() -> int:
    args = parse_args()

    # Load HDD and gas data from CSV overrides or Eurostat API.
    try:
        if args.hdd_csv:
            print(f"Loading HDD data from CSV: {args.hdd_csv}")
            hdd_raw = load_hdd_from_csv(args.hdd_csv)
        else:
            print("Downloading HDD data from Eurostat (nrg_chdd_m)...")
            hdd_raw = load_hdd_from_eurostat()

        if args.gas_csv:
            print(f"Loading gas data from CSV: {args.gas_csv}")
            gas_raw = load_gas_from_csv(args.gas_csv)
        else:
            print("Downloading gas data from Eurostat (nrg_cb_gasm)...")
            gas_raw = load_gas_from_eurostat()
    except Exception as exc:
        print(f"Error loading data: {exc}", file=sys.stderr)
        print(
            "Tip: pass --hdd-csv and --gas-csv with manually downloaded Eurostat exports.",
            file=sys.stderr,
        )
        return 1

    panel, hdd_method = build_monthly_panel(hdd_raw, gas_raw, use_eu27=args.use_eu27)
    if panel.empty:
        print("No overlapping heating-season months after alignment.", file=sys.stderr)
        return 1

    hdd = panel["heating_degree_days"]
    demand = panel["gas_demand"]

    hdd_stats = compute_summary_stats(hdd)
    gas_stats = compute_summary_stats(demand)
    correlation = float(hdd.corr(demand))
    beta = estimate_beta(hdd, demand)
    mean_winter_gas_demand = gas_stats["mean"]

    # 0.1°C colder ≈ 3 additional HDD over a 30-day month
    additional_hdd_01c = cooling_to_hdd(0.1)
    demand_increase_01c = additional_hdd_01c * beta
    percent_increase_01c = demand_increase_01c / mean_winter_gas_demand * 100.0

    print_summary(
        geo_label=panel["geo"].iloc[0],
        hdd_method=hdd_method,
        hdd_stats=hdd_stats,
        gas_stats=gas_stats,
        correlation=correlation,
        beta=beta,
        mean_winter_gas_demand=mean_winter_gas_demand,
        demand_increase_01c=demand_increase_01c,
        percent_increase_01c=percent_increase_01c,
    )

    results = build_results_table(CASE_STUDY_COOLING_C, beta, mean_winter_gas_demand)

    print("\nCase-study cooling shocks:")
    print(
        results.to_string(
            index=False,
            formatters={
                "Cooling shock (°C)": "{:,.2f}".format,
                "Additional HDD": "{:,.1f}".format,
                "Demand increase": "{:,.0f}".format,
                "Percent increase in winter gas demand": "{:,.4f}".format,
            },
        )
    )

    clean_output = CLEAN_OUTPUT_EU27 if args.use_eu27 else CLEAN_OUTPUT_BASKET
    results_output = RESULTS_OUTPUT_EU27 if args.use_eu27 else RESULTS_OUTPUT_BASKET

    panel.to_csv(clean_output, index=False)
    results.to_csv(results_output, index=False)
    print(f"\nSaved cleaned panel to: {clean_output}")
    print(f"Saved results table to:   {results_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
