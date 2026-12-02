"""Matplotlib multi-track wireline logs, stratigraphic cross-sections, and ML diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oilsands_qa.config import LITHOLOGY_CLASSES, LITHOLOGY_COLORS


def plot_multitrack_well_log(
    well_df: pd.DataFrame,
    picks_df: pd.DataFrame,
    output_path: Path,
    gr_sand_cutoff: float = 65.0,
) -> Path:
    """Plot 4-track wireline log (GR sand/shale fill, Resistivity, Porosity, Lithology)."""
    wdf = well_df.sort_values("depth_m").reset_index(drop=True)
    uwi = str(wdf["uwi"].iloc[0])
    well_name = str(wdf["well_name"].iloc[0])
    depth = wdf["depth_m"].to_numpy()
    gr = wdf["gr_gapi"].to_numpy()
    resd = np.clip(wdf["res_ohmm"].to_numpy(), 0.2, 500.0)
    rhob = wdf["rhob_gcc"].to_numpy()
    nphi = wdf["nphi_vv"].to_numpy()
    lith = wdf["predicted_lithology"].to_numpy()
    is_pay = wdf["is_net_pay"].to_numpy(dtype=bool)

    fig, axes = plt.subplots(
        1, 4, figsize=(13.5, 10.5), sharey=True,
        gridspec_kw={"width_ratios": [1.2, 1.2, 1.35, 0.95], "wspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    # Track 1: Gamma Ray with sand/shale shading
    ax1 = axes[0]
    ax1.plot(gr, depth, color="#1F2937", linewidth=1.1, label="GR (GAPI)")
    ax1.axvline(gr_sand_cutoff, color="#B45309", linestyle="--", linewidth=0.9, label="Sand/Shale Cutoff")
    ax1.fill_betweenx(depth, gr, gr_sand_cutoff, where=(gr <= gr_sand_cutoff), color="#F6D55C", alpha=0.65, label="Sand")
    ax1.fill_betweenx(depth, gr, gr_sand_cutoff, where=(gr > gr_sand_cutoff), color="#9AA5B1", alpha=0.55, label="Shale")
    ax1.set_xlim(0, 160)
    ax1.set_xlabel("Gamma Ray (GAPI)", fontweight="bold")
    ax1.set_ylabel("Measured Depth (m)", fontweight="bold")
    ax1.set_title("Track 1: GR\n(Sand / Shale)", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    # Track 2: Deep Resistivity (Log Scale) with Bitumen Pay Fill
    ax2 = axes[1]
    ax2.semilogx(resd, depth, color="#B91C1C", linewidth=1.2, label="RESD (OHMM)")
    ax2.axvline(10.0, color="#7C2D12", linestyle="--", linewidth=0.9, label="Pay Cutoff (10 Ω·m)")
    ax2.fill_betweenx(
        depth, 10.0, resd, where=is_pay, color="#F97316", alpha=0.45, label="Net Bitumen Pay"
    )
    ax2.set_xlim(0.2, 500.0)
    ax2.set_xlabel("Deep Resistivity (OHMM)", fontweight="bold")
    ax2.set_title("Track 2: Resistivity\n(Bitumen Pay)", fontsize=10, fontweight="bold")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    # Track 3: Bulk Density (RHOB) + Neutron Porosity (NPHI) Dual-Axis Overlay
    ax3 = axes[2]
    ax3.plot(rhob, depth, color="#DC2626", linewidth=1.1, label="RHOB (g/cc)")
    ax3.set_xlim(1.90, 2.85)
    ax3.set_xlabel("Bulk Density RHOB (g/cc)", color="#DC2626", fontweight="bold")
    ax3.tick_params(axis="x", colors="#DC2626")
    ax3.set_title("Track 3: Density-Neutron\n(Porosity)", fontsize=10, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.5)

    ax3_top = ax3.twiny()
    ax3_top.plot(nphi, depth, color="#2563EB", linewidth=1.1, linestyle="--", label="NPHI (v/v)")
    ax3_top.set_xlim(0.55, -0.05)  # Standard reversed sandstone-compatible scale
    ax3_top.set_xlabel("Neutron NPHI (v/v)", color="#2563EB", fontsize=8.5, fontweight="bold")
    ax3_top.tick_params(axis="x", colors="#2563EB", labelsize=8)

    # Map NPHI onto RHOB axis coordinates to shade density-neutron crossover
    nphi_on_rhob = 1.90 + (0.55 - nphi) / (0.55 - (-0.05)) * (2.85 - 1.90)
    ax3.fill_betweenx(
        depth, rhob, nphi_on_rhob, where=(rhob < nphi_on_rhob), color="#FDE68A", alpha=0.45, label="Porous Sand"
    )
    ax3.fill_betweenx(
        depth, rhob, nphi_on_rhob, where=(rhob >= nphi_on_rhob), color="#CBD5E1", alpha=0.45, label="Shale / Tight"
    )

    # Track 4: Predicted Lithology Facies Strip + Net Pay Sidebar
    ax4 = axes[3]
    step_m = float(np.median(np.diff(depth))) if len(depth) > 1 else 0.5
    for d_val, l_val, pay_flag in zip(depth, lith, is_pay):
        color = LITHOLOGY_COLORS.get(str(l_val), "#CCCCCC")
        ax4.barh(d_val, 0.80, height=step_m * 1.05, left=0.0, color=color, edgecolor="none")
        if pay_flag:
            ax4.barh(d_val, 0.18, height=step_m * 1.05, left=0.82, color="#111827", edgecolor="none")
    ax4.set_xlim(0, 1.0)
    ax4.set_xticks([0.4, 0.91])
    ax4.set_xticklabels(["Lithology", "Pay"], fontsize=8.5, fontweight="bold")
    ax4.set_title("Track 4: ML Facies\n& Net Pay", fontsize=10, fontweight="bold")

    # Overlay formation top markers across all 4 tracks
    wpicks = picks_df[picks_df["uwi"] == uwi].sort_values("top_depth_m") if not picks_df.empty else pd.DataFrame()
    min_d = float(depth.min())
    for _, prow in wpicks.iterrows():
        top_d = float(prow["top_depth_m"])
        fname = str(prow["formation_name"])
        for ax in axes:
            ax.axhline(top_d, color="#0F172A", linewidth=1.2, linestyle="-.")
        # Place badge just below the top boundary if the pick sits at log start depth
        near_top = (top_d - min_d) < 4.0
        y_text = top_d + 2.6 if near_top else top_d - 1.0
        ax1.text(
            4.0, y_text, f"Top {fname} ({top_d:.1f}m)",
            fontsize=8, fontweight="bold", color="#0F172A",
            va="top" if near_top else "bottom",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#94A3B8", alpha=0.9),
        )

    ax1.set_ylim(float(depth.max()), float(depth.min()))  # Depth increases downward

    # Facies legend below figure
    handles = [
        mpatches.Patch(color=LITHOLOGY_COLORS[cls], label=cls)
        for cls in LITHOLOGY_CLASSES
    ] + [mpatches.Patch(color="#111827", label="Net Pay Flag")]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        fontsize=8.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )

    net_pay_m = round(float(is_pay.sum()) * step_m, 1)
    fig.suptitle(
        f"Multi-Track Wireline Log & ML Lithology — {well_name} (UWI: {uwi}) | Net Pay: {net_pay_m:.1f} m",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.88, bottom=0.09, left=0.07, right=0.97)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_stratigraphic_cross_section(
    predictions_df: pd.DataFrame,
    picks_df: pd.DataFrame,
    output_path: Path,
    n_wells: int = 5,
) -> Path:
    """Plot SW-NE stratigraphic cross-section hung on the Wabiskaw top datum."""
    # Select wells sorted SW -> NE by (longitude + latitude)
    well_coords = (
        predictions_df[["uwi", "well_name", "latitude", "longitude"]]
        .drop_duplicates()
        .assign(sw_ne=lambda d: d["longitude"] + d["latitude"])
        .sort_values("sw_ne")
        .reset_index(drop=True)
    )
    if len(well_coords) > n_wells:
        idxs = np.linspace(0, len(well_coords) - 1, n_wells, dtype=int)
        selected = well_coords.iloc[idxs]
    else:
        selected = well_coords

    fig, ax = plt.subplots(figsize=(15.5, 8.2))
    fig.patch.set_facecolor("white")

    x_positions = np.arange(len(selected), dtype=float) * 2.4
    formations_to_tie = ["Wabiskaw", "McMurray", "Devonian_Waterways"]
    tie_coords: dict[str, list[tuple[float, float]]] = {f: [] for f in formations_to_tie}

    min_rel, max_rel = 0.0, 0.0
    for idx, (_, wrow) in enumerate(selected.iterrows()):
        uwi = str(wrow["uwi"])
        wdf = predictions_df[predictions_df["uwi"] == uwi].sort_values("depth_m")
        wpicks = picks_df[picks_df["uwi"] == uwi]

        # Datum = Wabiskaw top (relative depth = 0 at Wabiskaw top)
        wab = wpicks[wpicks["formation_name"].str.lower().str.contains("wabiskaw")]
        datum_m = float(wab["top_depth_m"].iloc[0]) if not wab.empty else float(wdf["depth_m"].min())

        rel_depth = wdf["depth_m"].to_numpy() - datum_m
        gr = wdf["gr_gapi"].to_numpy()
        lith = wdf["predicted_lithology"].to_numpy()
        step_m = float(np.median(np.diff(rel_depth))) if len(rel_depth) > 1 else 0.5
        min_rel = min(min_rel, float(rel_depth.min()))
        max_rel = max(max_rel, float(rel_depth.max()))

        x0 = x_positions[idx]
        # Left sub-track: normalized GR curve [x0 - 0.75, x0]
        gr_norm = np.clip(gr / 150.0, 0.0, 1.0)
        gr_x = (x0 - 0.78) + gr_norm * 0.72
        cutoff_x = (x0 - 0.78) + (65.0 / 150.0) * 0.72

        ax.plot(gr_x, rel_depth, color="#1F2937", linewidth=0.9)
        ax.fill_betweenx(rel_depth, gr_x, cutoff_x, where=(gr <= 65.0), color="#F6D55C", alpha=0.7)
        ax.fill_betweenx(rel_depth, gr_x, cutoff_x, where=(gr > 65.0), color="#94A3B8", alpha=0.5)

        # Right sub-track: ML Lithology column [x0 + 0.04, x0 + 0.52]
        for d_val, l_val in zip(rel_depth, lith):
            ax.barh(
                d_val,
                0.48,
                height=step_m * 1.1,
                left=x0 + 0.04,
                color=LITHOLOGY_COLORS.get(str(l_val), "#CCCCCC"),
                edgecolor="none",
            )

        # Record stratigraphic top tie points
        for fname in formations_to_tie:
            match = wpicks[wpicks["formation_name"] == fname]
            if not match.empty:
                tie_y = float(match["top_depth_m"].iloc[0]) - datum_m
                tie_coords[fname].append((x0, tie_y))

        # Well header label above panel
        net_pay_m = round(float(wdf["is_net_pay"].sum()) * step_m, 1)
        short_uwi = uwi.split("/")[1] if "/" in uwi else uwi
        ax.text(
            x0 - 0.12,
            min_rel - 4.0,
            f"{short_uwi}\nNet Pay: {net_pay_m:.1f}m",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#64748B"),
        )

    # Draw correlated stratigraphic tie lines between wells
    tie_styles = {
        "Wabiskaw": ("#0F766E", "-", "Top Wabiskaw (Datum)"),
        "McMurray": ("#B45309", "--", "Top McMurray Fm."),
        "Devonian_Waterways": ("#6D28D9", "-.", "Sub-Cretaceous Unconformity (Devonian)"),
    }
    for fname, pts in tie_coords.items():
        if len(pts) >= 2:
            xs, ys = zip(*pts)
            color, ls, label = tie_styles[fname]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=4.5, label=label)

    ax.set_ylim(max_rel + 4.0, min_rel - 12.0)
    ax.set_xlim(x_positions[0] - 1.2, x_positions[-1] + 1.0)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f"Well {i+1}\n({r['latitude']:.2f}°N, {r['longitude']:.2f}°W)" for i, (_, r) in enumerate(selected.iterrows())], fontsize=8.5)
    ax.set_ylabel("Depth Relative to Wabiskaw Datum (m)", fontweight="bold")
    ax.set_title(
        "Athabasca Oil Sands SW–NE Stratigraphic Cross-Section (Hung on Top Wabiskaw Datum)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    facies_handles = [mpatches.Patch(color=LITHOLOGY_COLORS[cls], label=cls) for cls in LITHOLOGY_CLASSES]
    line_handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles=line_handles + facies_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=4,
        fontsize=8.5,
        frameon=True,
    )
    fig.subplots_adjust(bottom=0.20, top=0.91, left=0.07, right=0.97)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_ml_diagnostics(
    confusion_df: pd.DataFrame,
    feature_importances_df: pd.DataFrame,
    cv_metrics: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot held-out GroupKFold confusion matrix and Random Forest feature importances."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    fig.patch.set_facecolor("white")

    # Left: Normalized Confusion Matrix
    cm = confusion_df.to_numpy(dtype=float)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums
    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = list(confusion_df.index)
    short_labels = [lbl.replace(" / ", "\n") for lbl in labels]
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.5)
    ax1.set_yticklabels(short_labels, fontsize=8.5)
    ax1.set_xlabel("Predicted Lithology", fontweight="bold")
    ax1.set_ylabel("Core Ground-Truth Lithology", fontweight="bold")
    ax1.set_title(
        f"GroupKFold Held-Out Well Confusion Matrix\n"
        f"(Acc={cv_metrics['overall_accuracy']:.3f}, Macro-F1={cv_metrics['overall_macro_f1']:.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
            ax1.text(
                j, i, f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.0f}%)",
                ha="center", va="center", color=text_color, fontsize=8,
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Recall Fraction")

    # Right: Feature Importances
    top_fi = feature_importances_df.head(12).iloc[::-1]
    ax2.barh(top_fi["feature"], top_fi["importance"], color="#1D4ED8", alpha=0.85)
    ax2.set_xlabel("Random Forest Gini Importance", fontweight="bold")
    ax2.set_title("Top Petrophysical Features for Lithology Classification", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.6)
    for idx, val in enumerate(top_fi["importance"]):
        ax2.text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=8.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path
