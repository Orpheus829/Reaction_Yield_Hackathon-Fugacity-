"""
Feature engineering for the reactor yield problem.

Physical reasoning:
- tau (residence time) = length_m / flow_rate_L_min. This assumes constant cross-sectional area, so velocity ~ flow_rate, and tau = length / velocity.
- Arrhenius kinetics are linear in 1/T, so inverse-temperature features are more model-friendly than Kelvin for downstream that isn't itself doing the Arrhenius nonlinearity explicitly (e.g. the GBM baseline).
- T_eff: fluid enters at inlet_temperature_K but the wall is held at jacket_temperature_K. 
  A real non-isothermal PFR's fluid temperature relaxes toward the jacket temperature as it travels down the tube, so we provide a family of candidate blends and let CV pick the best one rather than assuming.
"""
import numpy as np
import pandas as pd

R_GAS = 8.314  # J/(mol K)


def compute_tau(df: pd.DataFrame) -> pd.Series:
    return df["length_m"] / df["flow_rate_L_min"]


def t_eff_blend(df: pd.DataFrame, tau: pd.Series, c: float) -> pd.Series:
    """
    T_eff = jacket - (jacket - inlet) * exp(-c * tau)

    c -> 0:  T_eff -> inlet (fluid never equilibrates with jacket)
    c -> inf: T_eff -> jacket (instant equilibration)
    """
    return df["jacket_temperature_K"] - (
        df["jacket_temperature_K"] - df["inlet_temperature_K"]
    ) * np.exp(-c * tau)


def engineer_features(df: pd.DataFrame, t_eff_c: float = 1.0) -> pd.DataFrame:
    out = df.copy()
    tau = compute_tau(df)
    out["tau"] = tau

    out["T_inlet"] = df["inlet_temperature_K"]
    out["T_jacket"] = df["jacket_temperature_K"]
    out["T_eff"] = t_eff_blend(df, tau, t_eff_c)

    for name, T in [("inlet", out["T_inlet"]), ("jacket", out["T_jacket"]), ("eff", out["T_eff"])]:
        out[f"inv_T_{name}"] = 1.0 / T

    # Damkohler-style interaction proxies (k ~ exp(-Ea/RT), so tau/T and tau*invT are cheap linear-ish proxies for a GBM/linear model without committing to the actual Arrhenius nonlinearity)
    out["tau_times_Tjacket"] = tau * out["T_jacket"]
    out["tau_over_invT_eff"] = tau / out["inv_T_eff"]
    out["tau_sq"] = tau ** 2

    out["flow_x_conc"] = df["flow_rate_L_min"] * df["concentration_mol_L"]
    out["T_gap"] = df["jacket_temperature_K"] - df["inlet_temperature_K"]

    return out


RAW_FEATURES = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K",
]

ENGINEERED_FEATURES = [
    "tau",
    "T_inlet",
    "T_jacket",
    "T_eff",
    "inv_T_inlet",
    "inv_T_jacket",
    "inv_T_eff",
    "tau_times_Tjacket",
    "tau_sq",
    "flow_x_conc",
    "T_gap",
    "concentration_mol_L",
]
