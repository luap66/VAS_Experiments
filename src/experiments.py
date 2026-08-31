"""Experiments E1-E5 with CSV output and publication-quality plots."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.demand import NormalDemand, GammaDemand, DemandDistribution
from src.game import Instance, compute_all_values, is_superadditive, is_convex, is_simple
from src.instances import InstanceConfig, generate_instance, calibrate_gamma
from src.solution import shapley_values, least_core, find_k_star

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def _ensure_dirs():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------

def _setup_plot_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.figsize": (6, 4),
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "lines.linewidth": 1.5,
    })


# ---------------------------------------------------------------------------
# Helper: analyse one instance at one sigma_R
# ---------------------------------------------------------------------------

def analyse_instance(
    config: InstanceConfig,
    sigma_R: float,
    seed: int,
    demand_class: type[DemandDistribution] = NormalDemand,
    admin_func_type: str = "quadratic",
    check_properties: bool = False,
    stability: bool = True,
) -> dict:
    """Run full analysis for one (config, sigma_R, seed) triple.

    With stability=False all Least-Core LPs are skipped. They dominate the
    runtime (one LP per size k, the largest with 2^n - 2 constraints), so
    sweeps that only need k* should switch them off.
    """
    inst = generate_instance(config, sigma_R, seed, demand_class, admin_func_type)
    values = compute_all_values(inst)
    kstar_result = find_k_star(values, inst)

    k_star = kstar_result.k_star
    S_star = kstar_result.best_coalition
    v_star = values[S_star]

    # Shapley values for optimal coalition
    phi = shapley_values(values, inst.n, S_star)

    # Least core for optimal coalition
    if stability:
        lc = least_core(values, inst.n, S_star)
        eps_star = lc.epsilon
        blocking_star = lc.blocking_coalitions
    else:
        eps_star = float("nan")
        blocking_star = []

    # Game properties (expensive — only when requested)
    if check_properties:
        sup_add = is_superadditive(values, inst.n)
        convex = is_convex(values, inst.n)
        simple = is_simple(values, inst.n)
    else:
        sup_add = None
        convex = None
        simple = None

    # Stability frontier: largest k with eps* <= 0
    k_stable = 0
    eps_per_k: dict[int, float] = {}
    blocking_per_k: dict[int, list[int]] = {}
    if stability:
        for k in sorted(kstar_result.best_S_per_k.keys()):
            S_k = kstar_result.best_S_per_k[k]
            if k >= 2:
                lc_k = least_core(values, inst.n, S_k)
                eps_per_k[k] = lc_k.epsilon
                blocking_per_k[k] = lc_k.blocking_coalitions
                if lc_k.epsilon <= 1e-9:
                    k_stable = k
            else:
                eps_per_k[k] = 0.0
                blocking_per_k[k] = []
                k_stable = max(k_stable, 1)

    # Value of best stable coalition
    v_stable = kstar_result.v_max_per_k.get(k_stable, 0.0) if k_stable > 0 else 0.0

    return {
        "seed": seed,
        "sigma_R": sigma_R,
        "CV": sigma_R / config.mu_R,
        "k_star": k_star,
        "v_star": v_star,
        "eps_star": eps_star,
        "k_stable": k_stable,
        "v_stable": v_stable,
        "superadditive": sup_add,
        "convex": convex,
        "simple": simple,
        "v_max_per_k": kstar_result.v_max_per_k,
        "eps_per_k": eps_per_k,
        "shapley": phi,
        "blocking": blocking_star,
        "blocking_per_k": blocking_per_k,
        "composition": kstar_result.composition_info,
        "r": inst.r,
        "c": inst.c,
        "g": inst.g,
    }


# ---------------------------------------------------------------------------
# E1 — Main result
# ---------------------------------------------------------------------------

def run_e1(config: InstanceConfig, n_seeds: int = 30,
           cv_values: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E1: k*(sigma_R) and stability frontier over a CV grid."""
    _ensure_dirs()

    if cv_values is None:
        cv_values = np.linspace(0.02, 0.33, 15)

    rows = []
    profile_rows = []
    for seed in range(n_seeds):
        for cv in cv_values:
            sigma_R = config.cv_to_sigma_R(cv)
            result = analyse_instance(config, sigma_R, seed)
            # Composition of optimal coalition
            comp = result["composition"][result["k_star"]]
            members = comp["members"]

            # Shapley stats for coalition members only
            phi_members = result["shapley"][members]
            if len(phi_members) > 1 and np.sum(phi_members) > 0:
                shapley_gini = _gini(phi_members)
                r_members = result["r"][members]
                if np.std(r_members) > 0 and np.std(phi_members) > 0:
                    shapley_cap_corr = float(np.corrcoef(phi_members, r_members)[0, 1])
                else:
                    shapley_cap_corr = 0.0
            else:
                shapley_gini = 0.0
                shapley_cap_corr = 0.0

            # Price of stability
            v_star = result["v_star"]
            v_stable = result["v_stable"]
            price_of_stability = (v_star - v_stable) / v_star if v_star > 0 else 0.0

            rows.append({
                "seed": seed,
                "CV": cv,
                "sigma_R": sigma_R,
                "k_star": result["k_star"],
                "v_star": v_star,
                "eps_star": result["eps_star"],
                "k_stable": result["k_stable"],
                "v_stable": v_stable,
                "mean_cost_rank": comp["mean_cost_rank"],
                "mean_cap_rank": comp["mean_cap_rank"],
                "shapley_gini": shapley_gini,
                "shapley_cap_corr": shapley_cap_corr,
                "price_of_stability": price_of_stability,
            })
            for k in result["v_max_per_k"]:
                # Composition of the best coalition *of that size*, not only of
                # the optimal one. Needed to separate the price->capacity
                # rotation from the mechanical drift caused by k* growing.
                comp_k = result["composition"][k]
                profile_rows.append({
                    "seed": seed,
                    "CV": cv,
                    "k": k,
                    "v_max": result["v_max_per_k"][k],
                    "eps": result["eps_per_k"].get(k, 0.0),
                    "mean_cost_rank": comp_k["mean_cost_rank"],
                    "mean_cap_rank": comp_k["mean_cap_rank"],
                })
        print(f"  E1: seed {seed}/{n_seeds-1} done")

    df = pd.DataFrame(rows)
    df_profiles = pd.DataFrame(profile_rows)
    df.to_csv(RESULTS / "e1_main.csv", index=False)
    df_profiles.to_csv(RESULTS / "e1_profiles.csv", index=False)
    return df, df_profiles


def plot_e1(df: pd.DataFrame, df_profiles: pd.DataFrame):
    """Plot k*(CV), the stability frontier and their gap, with 95% bootstrap CIs.

    Bands are confidence intervals of the *mean*, not the spread across
    instances: the claims in the text are claims about means.
    """
    _setup_plot_style()

    cv_values = sorted(df["CV"].unique())
    ks_m, ks_lo, ks_hi = _mean_with_ci(df, "CV", "k_star", cv_values)
    kst_m, kst_lo, kst_hi = _mean_with_ci(df, "CV", "k_stable", cv_values)

    # The gap is a *paired* within-instance difference (common random numbers),
    # so it must be bootstrapped as a difference, not as two separate means.
    df = df.assign(gap=df["k_star"] - df["k_stable"])
    gap_m, gap_lo, gap_hi = _mean_with_ci(df, "CV", "gap", cv_values)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax = axes[0]
    ax.plot(cv_values, ks_m, "o-", color="black", markersize=4,
            label=r"$k^*$ (effizient)")
    ax.fill_between(cv_values, ks_lo, ks_hi, alpha=0.2, color="black")
    ax.plot(cv_values, kst_m, "s--", color="gray", markersize=4,
            label=r"$k_{\mathrm{stable}}$ ($\varepsilon^* \leq 0$)")
    ax.fill_between(cv_values, kst_lo, kst_hi, alpha=0.2, color="gray")
    ax.set_xlabel(r"$CV = \sigma_R / \mu_R$")
    ax.set_ylabel(r"Koalitionsgröße $k$")
    ax.legend(loc="best")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

    ax = axes[1]
    ax.plot(cv_values, gap_m, "o-", color="black", markersize=4)
    ax.fill_between(cv_values, gap_lo, gap_hi, alpha=0.2, color="black")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"$CV = \sigma_R / \mu_R$")
    ax.set_ylabel(r"Lücke $k^* - k_{\mathrm{stable}}$")

    fig.tight_layout()
    fig.savefig(FIGURES / "e1_kstar_vs_cv.pdf")
    plt.close(fig)


def plot_e1_composition(df: pd.DataFrame):
    """Plot composition of the optimal coalition: cost vs capacity rank over CV."""
    _setup_plot_style()
    fig, ax = plt.subplots()
    cv_values = sorted(df["CV"].unique())
    n = int(df["k_star"].max()) if "k_star" in df else 10

    for col, label, marker, color in [
        ("mean_cost_rank", "Mittl. Kostenrang (0 = günstigst)", "o", "black"),
        ("mean_cap_rank", r"Mittl. Kapazitätsrang (0 = größt)", "s", "gray"),
    ]:
        means, los, his = _mean_with_ci(df, "CV", col, cv_values)
        ax.plot(cv_values, means, f"{marker}-", color=color, markersize=4, label=label)
        ax.fill_between(cv_values, los, his, alpha=0.2, color=color)

    ax.axhline(4.5, color="lightgray", linewidth=0.8, linestyle="--")
    ax.annotate("Zufallsauswahl", xy=(cv_values[0], 4.5), xytext=(0, 3),
                textcoords="offset points", fontsize=8, color="gray")
    ax.set_xlabel(r"$CV$")
    ax.set_ylabel("Mittlerer Rang der Koalitionsmitglieder")
    ax.legend(loc="best")
    fig.savefig(FIGURES / "e1_composition.pdf")
    plt.close(fig)


def plot_e1_composition_fixed_k(df_profiles: pd.DataFrame, ks=(4, 5, 6)):
    """Composition of the best coalition of *fixed* size k, over CV.

    At fixed k the mean rank of a random k-subset is (n-1)/2 regardless of k,
    so any trend here cannot be an artefact of k* growing with CV.
    """
    _setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    shades = ["black", "dimgray", "darkgray"]
    markers = ["o", "s", "^"]

    for ax, col, ylabel in [
        (axes[0], "mean_cost_rank", "Mittl. Kostenrang (0 = günstigst)"),
        (axes[1], "mean_cap_rank", r"Mittl. Kapazitätsrang (0 = größt)"),
    ]:
        for i, k in enumerate(ks):
            sub = df_profiles[df_profiles["k"] == k]
            if sub.empty:
                continue
            cvs = sorted(sub["CV"].unique())
            means, los, his = _mean_with_ci(sub, "CV", col, cvs)
            ax.plot(cvs, means, marker=markers[i % len(markers)], linestyle="-",
                    color=shades[i % len(shades)], markersize=4, label=f"$k={k}$")
            ax.fill_between(cvs, los, his, alpha=0.15, color=shades[i % len(shades)])
        ax.axhline(4.5, color="lightgray", linewidth=0.8, linestyle="--")
        ax.set_xlabel(r"$CV$")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "e1_composition_fixed_k.pdf")
    plt.close(fig)


def plot_e1_shapley(df: pd.DataFrame):
    """Plot Shapley value distribution: Gini and capacity correlation vs CV."""
    _setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cv_values = sorted(df["CV"].unique())

    # Left: Gini coefficient
    ax = axes[0]
    means = [df[df["CV"] == cv]["shapley_gini"].mean() for cv in cv_values]
    q1s = [np.percentile(df[df["CV"] == cv]["shapley_gini"].values, 25) for cv in cv_values]
    q3s = [np.percentile(df[df["CV"] == cv]["shapley_gini"].values, 75) for cv in cv_values]
    ax.plot(cv_values, means, "o-", color="black", markersize=4)
    ax.fill_between(cv_values, q1s, q3s, alpha=0.2, color="black")
    ax.set_xlabel(r"$CV$")
    ax.set_ylabel("Gini-Koeffizient der Shapley-Werte")

    # Right: correlation Shapley vs capacity
    ax = axes[1]
    means = [df[df["CV"] == cv]["shapley_cap_corr"].mean() for cv in cv_values]
    q1s = [np.percentile(df[df["CV"] == cv]["shapley_cap_corr"].values, 25) for cv in cv_values]
    q3s = [np.percentile(df[df["CV"] == cv]["shapley_cap_corr"].values, 75) for cv in cv_values]
    ax.plot(cv_values, means, "o-", color="black", markersize=4)
    ax.fill_between(cv_values, q1s, q3s, alpha=0.2, color="black")
    ax.set_xlabel(r"$CV$")
    ax.set_ylabel(r"Korrelation $\phi_i$ vs. $r_i$")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")

    fig.tight_layout()
    fig.savefig(FIGURES / "e1_shapley.pdf")
    plt.close(fig)


def plot_e1_stability_price(df: pd.DataFrame):
    """Plot price of stability: relative value loss from choosing stable over optimal."""
    _setup_plot_style()
    fig, ax = plt.subplots()
    cv_values = sorted(df["CV"].unique())

    means = [df[df["CV"] == cv]["price_of_stability"].mean() for cv in cv_values]
    q1s = [np.percentile(df[df["CV"] == cv]["price_of_stability"].values, 25)
           for cv in cv_values]
    q3s = [np.percentile(df[df["CV"] == cv]["price_of_stability"].values, 75)
           for cv in cv_values]

    ax.plot(cv_values, means, "o-", color="black", markersize=4)
    ax.fill_between(cv_values, q1s, q3s, alpha=0.2, color="black")
    ax.set_xlabel(r"$CV$")
    ax.set_ylabel(r"Preis der Stabilität $(v^* - v_{\mathrm{stable}}) / v^*$")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))
    fig.savefig(FIGURES / "e1_stability_price.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# E2 — Admin cost variation
# ---------------------------------------------------------------------------

def run_e2(config: InstanceConfig, cv_fixed: float = 0.15,
           n_seeds: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E2: vary gamma and admin function form."""
    _ensure_dirs()

    sigma_R = config.cv_to_sigma_R(cv_fixed)

    # Get scale for gamma_tilde
    test_inst = generate_instance(config, sigma_R, 0)
    scale = test_inst.g * config.mu_R

    gamma_tildes = np.linspace(0.001, 0.08, 12)
    func_types = ["quadratic", "linear", "klogk"]

    rows = []
    profile_rows = []
    for func_type in func_types:
        for gt in gamma_tildes:
            gamma_abs = gt * scale
            cfg = InstanceConfig(
                n=config.n, lam=config.lam, kappa=config.kappa,
                s=config.s, rho=config.rho, gamma=gamma_abs,
            )
            for seed in range(n_seeds):
                result = analyse_instance(cfg, sigma_R, seed,
                                          admin_func_type=func_type)
                rows.append({
                    "seed": seed,
                    "gamma_tilde": gt,
                    "func_type": func_type,
                    "k_star": result["k_star"],
                    "v_star": result["v_star"],
                    "eps_star": result["eps_star"],
                })
                for k in result["v_max_per_k"]:
                    profile_rows.append({
                        "seed": seed,
                        "gamma_tilde": gt,
                        "func_type": func_type,
                        "k": k,
                        "v_max": result["v_max_per_k"][k],
                    })
        print(f"  E2: func_type={func_type} done")

    df = pd.DataFrame(rows)
    df_profiles = pd.DataFrame(profile_rows)
    df.to_csv(RESULTS / "e2_admin.csv", index=False)
    df_profiles.to_csv(RESULTS / "e2_profiles.csv", index=False)
    return df, df_profiles


def plot_e2(df: pd.DataFrame, df_profiles: pd.DataFrame):
    _setup_plot_style()
    fig, ax = plt.subplots()

    markers = {"quadratic": "o", "linear": "s", "klogk": "^"}
    line_styles = {"quadratic": "-", "linear": "--", "klogk": ":"}
    colors = {"quadratic": "black", "linear": "dimgray", "klogk": "silver"}
    labels = {
        "quadratic": r"$\gamma k^2$",
        "linear": r"$\gamma k$",
        "klogk": r"$\gamma k \ln k$",
    }

    for func_type in ["quadratic", "linear", "klogk"]:
        sub = df[df["func_type"] == func_type]
        gts = sorted(sub["gamma_tilde"].unique())
        means = [sub[sub["gamma_tilde"] == gt]["k_star"].mean() for gt in gts]
        q1s = [np.percentile(sub[sub["gamma_tilde"] == gt]["k_star"].values, 25)
               for gt in gts]
        q3s = [np.percentile(sub[sub["gamma_tilde"] == gt]["k_star"].values, 75)
               for gt in gts]
        ax.plot(gts, means, marker=markers[func_type], linestyle=line_styles[func_type],
                color=colors[func_type], markersize=4, label=labels[func_type])
        ax.fill_between(gts, q1s, q3s, alpha=0.15, color=colors[func_type])

    ax.set_xlabel(r"$\tilde{\gamma} = \gamma / (g \cdot \mu_R)$")
    ax.set_ylabel(r"$k^*$")
    ax.legend(loc="best")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.savefig(FIGURES / "e2_admin_kstar.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# E3 — Correlation
# ---------------------------------------------------------------------------

def run_e3(config: InstanceConfig, n_seeds: int = 30,
           cv_values: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E3: vary rho (correlation between r_i and c_i)."""
    _ensure_dirs()

    if cv_values is None:
        cv_values = np.linspace(0.02, 0.33, 10)

    rhos = [-0.8, -0.4, 0.0, 0.4, 0.8]
    rows = []
    profile_rows = []

    for rho in rhos:
        cfg = InstanceConfig(
            n=config.n, lam=config.lam, kappa=config.kappa,
            s=config.s, rho=rho, gamma=config.gamma,
        )
        for seed in range(n_seeds):
            for cv in cv_values:
                sigma_R = cfg.cv_to_sigma_R(cv)
                result = analyse_instance(cfg, sigma_R, seed)
                rows.append({
                    "seed": seed,
                    "rho": rho,
                    "CV": cv,
                    "k_star": result["k_star"],
                    "v_star": result["v_star"],
                    "eps_star": result["eps_star"],
                    "k_stable": result["k_stable"],
                })
                for k in result["v_max_per_k"]:
                    profile_rows.append({
                        "seed": seed,
                        "rho": rho,
                        "CV": cv,
                        "k": k,
                        "v_max": result["v_max_per_k"][k],
                    })
        print(f"  E3: rho={rho} done")

    df = pd.DataFrame(rows)
    df_profiles = pd.DataFrame(profile_rows)
    df.to_csv(RESULTS / "e3_correlation.csv", index=False)
    df_profiles.to_csv(RESULTS / "e3_profiles.csv", index=False)
    return df, df_profiles


def plot_e3(df: pd.DataFrame, df_profiles: pd.DataFrame):
    _setup_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    rhos = sorted(df["rho"].unique())
    linestyles = ["-", "--", "-.", ":", "-"]
    grays = ["black", "dimgray", "gray", "darkgray", "silver"]

    markers = ["o", "s", "^", "D", "v"]

    for ax_idx, (col, ylabel) in enumerate([
        ("k_star", r"$k^*$"),
        ("eps_star", r"$\varepsilon^*$"),
    ]):
        ax = axes[ax_idx]
        for i, rho in enumerate(rhos):
            sub = df[df["rho"] == rho]
            cvs = sorted(sub["CV"].unique())
            means, los, his = _mean_with_ci(sub, "CV", col, cvs)
            ax.plot(cvs, means, marker=markers[i], linestyle=linestyles[i],
                    color=grays[i], label=rf"$\rho={rho}$", markersize=4)
            ax.fill_between(cvs, los, his, alpha=0.12, color=grays[i])
        ax.set_xlabel(r"$CV$")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", fontsize=8)
        if col == "k_star":
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

    fig.tight_layout()
    fig.savefig(FIGURES / "e3_correlation.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# E4 — Robustness: Normal vs Gamma demand
# ---------------------------------------------------------------------------

def run_e4(config: InstanceConfig, n_seeds: int = 30,
           cv_values: np.ndarray | None = None) -> pd.DataFrame:
    """E4: compare NormalDemand and GammaDemand over full CV range."""
    _ensure_dirs()

    if cv_values is None:
        cv_values = np.linspace(0.02, 0.5, 15)

    rows = []
    for demand_name, demand_class in [("Normal", NormalDemand), ("Gamma", GammaDemand)]:
        for seed in range(n_seeds):
            for cv in cv_values:
                sigma_R = config.cv_to_sigma_R(cv)
                result = analyse_instance(config, sigma_R, seed,
                                          demand_class=demand_class)
                rows.append({
                    "seed": seed,
                    "CV": cv,
                    "distribution": demand_name,
                    "k_star": result["k_star"],
                    "v_star": result["v_star"],
                    "eps_star": result["eps_star"],
                    "k_stable": result["k_stable"],
                })
            print(f"  E4: {demand_name} seed {seed}/{n_seeds-1} done")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e4_robustness.csv", index=False)
    return df


def plot_e4(df: pd.DataFrame):
    """Plot k* comparison between Normal and Gamma demand."""
    _setup_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    styles = {"Normal": ("-", "black"), "Gamma": ("--", "dimgray")}

    # Left: k* vs CV
    ax = axes[0]
    markers = {"Normal": "o", "Gamma": "s"}
    for dist_name, (ls, color) in styles.items():
        sub = df[df["distribution"] == dist_name]
        cvs = sorted(sub["CV"].unique())
        means = [sub[sub["CV"] == cv]["k_star"].mean() for cv in cvs]
        q1s = [np.percentile(sub[sub["CV"] == cv]["k_star"].values, 25) for cv in cvs]
        q3s = [np.percentile(sub[sub["CV"] == cv]["k_star"].values, 75) for cv in cvs]
        ax.plot(cvs, means, marker=markers[dist_name], linestyle=ls, color=color,
                markersize=4, label=dist_name)
        ax.fill_between(cvs, q1s, q3s, alpha=0.15, color=color)
    ax.axvline(1/3, color="lightgray", linewidth=0.8, linestyle=":",
               label=r"$CV = 1/3$")
    ax.set_xlabel(r"$CV$")
    ax.set_ylabel(r"$k^*$")
    ax.legend(loc="best", fontsize=8)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

    # Right: eps* vs CV
    ax = axes[1]
    for dist_name, (ls, color) in styles.items():
        sub = df[df["distribution"] == dist_name]
        cvs = sorted(sub["CV"].unique())
        means = [sub[sub["CV"] == cv]["eps_star"].mean() for cv in cvs]
        ax.plot(cvs, means, linestyle=ls, color=color, label=dist_name)
    ax.axvline(1/3, color="lightgray", linewidth=0.8, linestyle=":",
               label=r"$CV = 1/3$")
    ax.set_xlabel(r"$CV$")
    ax.set_ylabel(r"$\varepsilon^*$")
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "e4_robustness.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# E6 — Regime map over (gamma_tilde, CV)
# ---------------------------------------------------------------------------

def run_regime(config: InstanceConfig, n_seeds: int = 30,
               gamma_tildes: np.ndarray | None = None,
               cv_values: np.ndarray | None = None) -> pd.DataFrame:
    """Regime map: k* over the (gamma_tilde, CV) plane.

    E2 varies gamma only at a fixed CV, so the interaction of coordination cost
    and uncertainty is unmeasured — yet it decides the *sign* of dk*/dCV.

    Shortcut: admin(k) = gamma*k^2 depends on |S| only, so for a fixed
    (seed, CV) the gross values E[profit] do not depend on gamma at all. They
    are computed once and the entire gamma_tilde axis is swept by subtracting
    gamma*k^2 from the per-size maxima. Exact, not an approximation, and it
    takes the gamma axis out of the expensive loop.

    gamma_tilde is applied per instance (gamma = gamma_tilde * g_i * mu_R) so
    that it stays comparable across instances even though g = max_i c_i varies.
    """
    _ensure_dirs()

    if gamma_tildes is None:
        gamma_tildes = np.array([0.0015, 0.003, 0.006, 0.009, 0.012, 0.018])
    if cv_values is None:
        cv_values = np.linspace(0.02, 0.33, 8)

    base = InstanceConfig(n=config.n, lam=config.lam, kappa=config.kappa,
                          s=config.s, rho=config.rho, gamma=0.0)

    rows = []
    for seed in range(n_seeds):
        for cv in cv_values:
            sigma_R = base.cv_to_sigma_R(cv)
            inst = generate_instance(base, sigma_R, seed)
            values = compute_all_values(inst)
            res = find_k_star(values, inst)
            gross = res.v_max_per_k  # gamma = 0 -> gross per-size maxima
            scale = inst.g * base.mu_R

            for gt in gamma_tildes:
                gamma_abs = float(gt) * scale
                net = {k: gross[k] - (gamma_abs * k ** 2 if k >= 2 else 0.0)
                       for k in gross}
                k_star = max(net, key=lambda k: net[k])
                # The best coalition *of a given size* does not depend on gamma,
                # so the composition can be read off the gamma = 0 run.
                comp = res.composition_info[k_star]
                rows.append({
                    "seed": seed,
                    "CV": float(cv),
                    "gamma_tilde": float(gt),
                    "k_star": k_star,
                    "v_star": net[k_star],
                    "admin_share": float(gt) * k_star ** 2,
                    "mean_cost_rank": comp["mean_cost_rank"],
                    "mean_cap_rank": comp["mean_cap_rank"],
                })
        print(f"  Regime: seed {seed}/{n_seeds-1} done")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e6_regime.csv", index=False)
    return df


def plot_regime(df: pd.DataFrame):
    """k*(CV) per gamma_tilde, plus the slope dk*/dCV with bootstrap CIs."""
    _setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    gts = sorted(df["gamma_tilde"].unique())
    cvs = sorted(df["CV"].unique())
    shades = np.linspace(0.0, 0.75, len(gts))
    markers = ["o", "s", "^", "D", "v", "<", ">", "p"]

    ax = axes[0]
    for i, gt in enumerate(gts):
        sub = df[df["gamma_tilde"] == gt]
        means, _, _ = _mean_with_ci(sub, "CV", "k_star", cvs)
        share = sub["admin_share"].mean()
        ax.plot(cvs, means, marker=markers[i % len(markers)], linestyle="-",
                color=str(shades[i]), markersize=4,
                label=rf"$\tilde\gamma={gt:g}$ ({share:.0%})")
    ax.set_xlabel(r"$CV = \sigma_R/\mu_R$")
    ax.set_ylabel(r"$k^*$")
    ax.legend(loc="best", fontsize=7, title="(Verwaltungslast am Optimum)",
              title_fontsize=7)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

    # Slope as a paired within-instance difference (common random numbers).
    ax = axes[1]
    cv_lo, cv_hi = cvs[0], cvs[-1]
    slopes, los, his = [], [], []
    for gt in gts:
        sub = df[df["gamma_tilde"] == gt]
        a = sub[sub["CV"] == cv_lo].sort_values("seed")["k_star"].values
        b = sub[sub["CV"] == cv_hi].sort_values("seed")["k_star"].values
        d = (b - a).astype(float)
        slopes.append(float(np.mean(d)))
        lo, hi = _bootstrap_ci(d)
        los.append(lo)
        his.append(hi)
    slopes = np.array(slopes)
    yerr = np.vstack([slopes - np.array(los), np.array(his) - slopes])
    ax.errorbar(gts, slopes, yerr=yerr, fmt="o-", color="black",
                markersize=4, capsize=3, linewidth=1.2)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"$\tilde{\gamma} = \gamma/(g\,\mu_R)$")
    ax.set_ylabel(rf"$\Delta k^*$ über $CV \in [{cv_lo:.2f},\,{cv_hi:.2f}]$")

    fig.tight_layout()
    fig.savefig(FIGURES / "e6_regime.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Game properties on a subsample
# ---------------------------------------------------------------------------

def run_properties(config: InstanceConfig, seeds=(0, 1, 2, 3, 4),
                   cv_values=(0.05, 0.15, 0.30)) -> pd.DataFrame:
    """Check superadditivity / convexity / simplicity on a small subsample.

    is_convex is O(4^n); a subsample is enough for the qualitative claim that
    superadditivity breaks once coordination cost is present.
    """
    _ensure_dirs()
    rows = []
    for seed in seeds:
        for cv in cv_values:
            sigma_R = config.cv_to_sigma_R(cv)
            res = analyse_instance(config, sigma_R, seed,
                                   check_properties=True, stability=False)
            rows.append({
                "seed": seed, "CV": cv,
                "superadditive": res["superadditive"],
                "convex": res["convex"],
                "simple": res["simple"],
                "k_star": res["k_star"],
            })
        print(f"  Properties: seed {seed} done")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "properties.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Diagnostic: realised vs nominal correlation
# ---------------------------------------------------------------------------

def diagnose_rho(config: InstanceConfig, n_seeds: int = 200) -> pd.DataFrame:
    """Realised Spearman correlation of (r_i, c_i) vs the nominal copula rho.

    The generator rejects draws with r_i == 0, which conditions the joint
    distribution; and a Gaussian copula parameter is not itself a rank
    correlation. E3 rests on rho, so the gap has to be quantified.
    """
    from scipy.stats import spearmanr

    _ensure_dirs()
    rows = []
    for rho in [-0.8, -0.4, 0.0, 0.4, 0.8]:
        cfg = InstanceConfig(n=config.n, lam=config.lam, kappa=config.kappa,
                             s=config.s, rho=rho, gamma=config.gamma)
        rs, cs = [], []
        for seed in range(n_seeds):
            inst = generate_instance(cfg, cfg.cv_to_sigma_R(0.15), seed)
            rs.append(inst.r)
            cs.append(inst.c)
        rho_hat = float(spearmanr(np.concatenate(rs), np.concatenate(cs)).statistic)
        rows.append({"rho_nominal": rho, "rho_spearman_realised": rho_hat,
                     "n_pairs": int(sum(len(x) for x in rs))})
        print(f"  rho nominal {rho:+.1f} -> realised Spearman {rho_hat:+.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "rho_diagnostic.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# E5 — Instance detail export (seed 0)
# ---------------------------------------------------------------------------

def export_seed0_detail(config: InstanceConfig, cv_values: np.ndarray | None = None):
    """Export detailed results for seed 0 as example instance."""
    _ensure_dirs()

    if cv_values is None:
        cv_values = np.array([0.05, 0.15, 0.3])

    # Export instance data
    sigma_R = config.cv_to_sigma_R(cv_values[0])
    inst = generate_instance(config, sigma_R, seed=0)
    inst_df = pd.DataFrame({
        "player": list(range(inst.n)),
        "r_i": inst.r,
        "c_i": inst.c,
    })
    inst_df.to_csv(RESULTS / "seed0_instance.csv", index=False)

    # Export per-CV analysis
    rows = []
    blocking_rows = []
    for cv in cv_values:
        sigma_R = config.cv_to_sigma_R(cv)
        result = analyse_instance(config, sigma_R, seed=0)
        # Values are needed to annotate the blocking coalitions with v(T).
        inst_cv = generate_instance(config, sigma_R, seed=0)
        values_cv = compute_all_values(inst_cv)

        for k in sorted(result["v_max_per_k"].keys()):
            S_members = result["composition"][k]["members"]
            blocking = result["blocking_per_k"].get(k, [])

            rows.append({
                "CV": cv,
                "k": k,
                "v_max": result["v_max_per_k"][k],
                "eps": result["eps_per_k"].get(k, 0.0),
                "mean_cost_rank": result["composition"][k]["mean_cost_rank"],
                "mean_cap_rank": result["composition"][k]["mean_cap_rank"],
                "S_k": "{" + ",".join(str(i) for i in S_members) + "}",
                "n_blocking": len(blocking),
            })

            # One row per blocking coalition T, with the members of S_k it
            # leaves out — that is what makes the instability attributable.
            for T in blocking:
                T_members = [i for i in range(inst_cv.n) if T & (1 << i)]
                excluded = [i for i in S_members if i not in T_members]
                blocking_rows.append({
                    "CV": cv,
                    "k": k,
                    "eps": result["eps_per_k"].get(k, 0.0),
                    "S_k": "{" + ",".join(str(i) for i in S_members) + "}",
                    "T": "{" + ",".join(str(i) for i in T_members) + "}",
                    "size_T": len(T_members),
                    "v_T": values_cv[T],
                    "excluded": "{" + ",".join(str(i) for i in excluded) + "}",
                    "excluded_r": ";".join(f"{inst_cv.r[i]:g}" for i in excluded),
                    "excluded_c": ";".join(f"{inst_cv.c[i]:.3f}" for i in excluded),
                })

    detail_df = pd.DataFrame(rows)
    detail_df.to_csv(RESULTS / "seed0_detail.csv", index=False)
    pd.DataFrame(blocking_rows).to_csv(RESULTS / "seed0_blocking.csv", index=False)

    # Plot v_max(k) and eps(k) for seed 0
    _setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    markers = ["o", "s", "^", "D", "v", "<", ">", "p"]
    styles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    grays = np.linspace(0, 0.7, len(cv_values))

    for i, cv in enumerate(cv_values):
        sub = detail_df[detail_df["CV"] == cv]
        color = str(grays[i])
        ax1.plot(sub["k"], sub["v_max"], marker=markers[i % len(markers)],
                 linestyle=styles[i % len(styles)], color=color,
                 label=f"CV={cv:.2f}")
        ax2.plot(sub["k"], sub["eps"], marker=markers[i % len(markers)],
                 linestyle=styles[i % len(styles)], color=color,
                 label=f"CV={cv:.2f}")

    ax1.set_xlabel(r"$k$")
    ax1.set_ylabel(r"$v_{\max}(k)$")
    ax1.legend(loc="best")
    ax2.set_xlabel(r"$k$")
    ax2.set_ylabel(r"$\varepsilon^*(k)$")
    ax2.axhline(0, color="black", linewidth=0.5, linestyle=":")
    ax2.legend(loc="best")

    fig.tight_layout()
    fig.savefig(FIGURES / "seed0_profiles.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Gini coefficient helper
# ---------------------------------------------------------------------------

def _gini(values: np.ndarray) -> float:
    """Gini coefficient of a distribution (0 = perfectly equal, 1 = maximally unequal)."""
    values = np.sort(values)
    n = len(values)
    if n <= 1 or np.sum(values) == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float(np.sum((2 * index - n - 1) * values) / (n * np.sum(values)))


# ---------------------------------------------------------------------------
# Bootstrap CI helper
# ---------------------------------------------------------------------------

def _bootstrap_ci(data: np.ndarray, n_boot: int = 2000,
                  alpha: float = 0.05) -> tuple[float, float]:
    """95% bootstrap percentile confidence interval for the mean."""
    rng = np.random.default_rng(42)
    n = len(data)
    if n <= 1:
        m = float(np.mean(data))
        return m, m
    boot_means = np.array([
        np.mean(rng.choice(data, size=n, replace=True))
        for _ in range(n_boot)
    ])
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return lo, hi


def _mean_with_ci(df: pd.DataFrame, group_col: str, value_col: str,
                  groups) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group means with 95% bootstrap CIs, aligned to `groups`."""
    means, los, his = [], [], []
    for gval in groups:
        d = df[df[group_col] == gval][value_col].values.astype(float)
        d = d[~np.isnan(d)]
        if len(d) == 0:
            means.append(np.nan)
            los.append(np.nan)
            his.append(np.nan)
            continue
        means.append(float(np.mean(d)))
        lo, hi = _bootstrap_ci(d)
        los.append(lo)
        his.append(hi)
    return np.array(means), np.array(los), np.array(his)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run coalition experiments")
    parser.add_argument("--experiments", nargs="+",
                        default=["calibrate", "e1", "e3", "e4", "seed0"],
                        choices=["calibrate", "e1", "e2", "e3", "e4", "seed0",
                                 "regime", "properties", "rhodiag", "all"])
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()

    if "all" in args.experiments:
        args.experiments = ["calibrate", "e1", "e3", "e4", "seed0",
                            "regime", "properties", "rhodiag"]

    config = InstanceConfig(n=args.n, lam=3.0, kappa=4.0, s=0.3, rho=0.0)

    if "calibrate" in args.experiments:
        print("=== Calibrating gamma ===")
        gamma = calibrate_gamma(config, cv_mid=0.15, seed=0)
        gamma_tilde = gamma / (generate_instance(config, config.cv_to_sigma_R(0.15), 0).g * config.mu_R)
        print(f"  gamma = {gamma:.6f}")
        print(f"  gamma_tilde = {gamma_tilde:.6f}")
        config = InstanceConfig(
            n=config.n, lam=config.lam, kappa=config.kappa,
            s=config.s, rho=config.rho, gamma=gamma,
        )
    else:
        # Use a default gamma if not calibrating
        test_inst = generate_instance(config, config.cv_to_sigma_R(0.15), 0)
        config = InstanceConfig(
            n=config.n, lam=config.lam, kappa=config.kappa,
            s=config.s, rho=config.rho,
            gamma=0.02 * test_inst.g * config.mu_R,
        )

    cv_grid = np.linspace(0.02, 0.33, 15)

    if "e1" in args.experiments:
        print("=== E1: Main result ===")
        df_e1, df_e1_profiles = run_e1(config, n_seeds=args.n_seeds, cv_values=cv_grid)
        plot_e1(df_e1, df_e1_profiles)
        plot_e1_composition(df_e1)
        plot_e1_composition_fixed_k(df_e1_profiles)
        plot_e1_shapley(df_e1)
        plot_e1_stability_price(df_e1)
        # Print summary
        for cv in [0.05, 0.15, 0.3]:
            sub = df_e1[df_e1["CV"].round(3) == round(cv, 3)]
            if len(sub) > 0:
                print(f"  CV={cv:.2f}: k*={sub['k_star'].mean():.1f}, "
                      f"eps*={sub['eps_star'].mean():.3f}, "
                      f"k_stable={sub['k_stable'].mean():.1f}")

    if "e2" in args.experiments:
        print("=== E2: Admin cost variation ===")
        df_e2, df_e2_profiles = run_e2(config, n_seeds=args.n_seeds)
        plot_e2(df_e2, df_e2_profiles)

    if "e3" in args.experiments:
        print("=== E3: Correlation ===")
        df_e3, df_e3_profiles = run_e3(config, n_seeds=args.n_seeds,
                        cv_values=np.linspace(0.05, 0.33, 8))
        plot_e3(df_e3, df_e3_profiles)

    if "e4" in args.experiments:
        print("=== E4: Robustness Normal vs Gamma ===")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            df_e4 = run_e4(config, n_seeds=args.n_seeds)
        plot_e4(df_e4)

    if "regime" in args.experiments:
        print("=== E6: Regime map (gamma_tilde x CV) ===")
        df_reg = run_regime(config, n_seeds=args.n_seeds)
        plot_regime(df_reg)
        cvs = sorted(df_reg["CV"].unique())
        print(f"  Slope dk* over CV in [{cvs[0]:.2f}, {cvs[-1]:.2f}]:")
        for gt in sorted(df_reg["gamma_tilde"].unique()):
            sub = df_reg[df_reg["gamma_tilde"] == gt]
            a = sub[sub["CV"] == cvs[0]].sort_values("seed")["k_star"].values
            b = sub[sub["CV"] == cvs[-1]].sort_values("seed")["k_star"].values
            d = (b - a).astype(float)
            lo, hi = _bootstrap_ci(d)
            print(f"    gamma_tilde={gt:.4f}: dk*={d.mean():+.2f} "
                  f"[{lo:+.2f},{hi:+.2f}]  admin@opt={sub['admin_share'].mean():.1%}")

    if "properties" in args.experiments:
        print("=== Game properties (subsample) ===")
        df_prop = run_properties(config)
        print(df_prop.to_string(index=False))

    if "rhodiag" in args.experiments:
        print("=== Diagnostic: realised vs nominal rho ===")
        diagnose_rho(config)

    if "seed0" in args.experiments:
        print("=== Seed 0 detail export ===")
        export_seed0_detail(config, cv_values=np.array([0.05, 0.15, 0.3]))

    print("Done. Results in results/, figures in figures/.")


if __name__ == "__main__":
    main()
