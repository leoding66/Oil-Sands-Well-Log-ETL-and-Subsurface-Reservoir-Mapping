"""GeoPandas regional Alberta & Athabasca Oil Sands net-pay isopach mapping."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from shapely.geometry import LineString, Point, Polygon

# Official projection for NE Alberta / Athabasca Oil Sands Area
WGS84_EPSG = "EPSG:4326"
UTM12N_EPSG = "EPSG:26912"  # NAD83 / UTM zone 12N (meters)


def _alberta_basemap_layers() -> dict[str, gpd.GeoDataFrame]:
    """Construct clean GeoPandas vector layers for Alberta, AOSA, rivers, and cities."""
    # Simplified accurate Alberta provincial boundary (lon, lat)
    alberta_poly = Polygon(
        [
            (-120.00, 60.00),
            (-110.00, 60.00),
            (-110.00, 49.00),
            (-114.07, 49.00),
            (-114.80, 50.00),
            (-115.65, 51.00),
            (-117.30, 52.20),
            (-118.45, 53.00),
            (-120.00, 54.00),
            (-120.00, 60.00),
        ]
    )

    # Approximate Athabasca Oil Sands Area (AOSA) administrative region
    aosa_poly = Polygon(
        [
            (-113.80, 55.20),
            (-110.00, 55.20),
            (-110.00, 58.15),
            (-112.90, 58.15),
            (-113.80, 57.10),
            (-113.80, 55.20),
        ]
    )

    # Approximate Athabasca River course through the Fort McMurray study area
    athabasca_river = LineString(
        [
            (-112.50, 56.35),
            (-112.05, 56.55),
            (-111.70, 56.66),
            (-111.38, 56.73),
            (-111.46, 56.92),
            (-111.58, 57.15),
            (-111.63, 57.45),
            (-111.45, 57.80),
        ]
    )

    cities = gpd.GeoDataFrame(
        {
            "name": ["Fort McMurray", "Edmonton", "Calgary"],
            "role": ["Oil Sands Hub", "Capital", "Energy Hub"],
        },
        geometry=[Point(-111.3803, 56.7267), Point(-113.4938, 53.5461), Point(-114.0719, 51.0447)],
        crs=WGS84_EPSG,
    )

    return {
        "alberta": gpd.GeoDataFrame({"name": ["Alberta"]}, geometry=[alberta_poly], crs=WGS84_EPSG),
        "aosa": gpd.GeoDataFrame(
            {"name": ["Athabasca Oil Sands Area"]}, geometry=[aosa_poly], crs=WGS84_EPSG
        ),
        "river": gpd.GeoDataFrame(
            {"name": ["Athabasca River"]}, geometry=[athabasca_river], crs=WGS84_EPSG
        ),
        "cities": cities,
    }


def create_alberta_net_pay_map(
    well_net_pay_df: pd.DataFrame,
    figure_path: Path,
    gis_dir: Path,
) -> dict[str, Path]:
    """Map well coordinates across Alberta with GeoPandas and overlay interpolated net-pay contours."""
    layers_wgs = _alberta_basemap_layers()
    layers_utm = {k: gdf.to_crs(UTM12N_EPSG) for k, gdf in layers_wgs.items()}

    wells_wgs = gpd.GeoDataFrame(
        well_net_pay_df.copy(),
        geometry=gpd.points_from_xy(well_net_pay_df["longitude"], well_net_pay_df["latitude"]),
        crs=WGS84_EPSG,
    )
    wells_utm = wells_wgs.to_crs(UTM12N_EPSG)

    # Export GeoJSON vector file for GIS interoperability
    gis_dir.mkdir(parents=True, exist_ok=True)
    wells_geojson = gis_dir / "athabasca_wells.geojson"
    wells_wgs.to_file(wells_geojson, driver="GeoJSON")

    # Build smooth RBF interpolation grid for Net Pay (m) in projected UTM meters
    xs = wells_utm.geometry.x.to_numpy()
    ys = wells_utm.geometry.y.to_numpy()
    zs = wells_utm["net_pay_m"].to_numpy(dtype=float)

    pad_x = max((xs.max() - xs.min()) * 0.14, 6000.0)
    pad_y = max((ys.max() - ys.min()) * 0.14, 6000.0)
    gx = np.linspace(xs.min() - pad_x, xs.max() + pad_x, 140)
    gy = np.linspace(ys.min() - pad_y, ys.max() + pad_y, 140)
    grid_x, grid_y = np.meshgrid(gx, gy)

    coords_in = np.column_stack([xs, ys])
    rbf = RBFInterpolator(coords_in, zs, kernel="thin_plate_spline", smoothing=1.5)
    grid_z = rbf(np.column_stack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
    grid_z = np.clip(grid_z, 0.0, max(float(zs.max()) * 1.15, 5.0))

    # Mask interpolation beyond buffered convex hull of wells to avoid wild edge extrapolation
    hull = wells_utm.geometry.union_all().convex_hull.buffer(9500.0)
    mask = np.zeros(grid_x.shape, dtype=bool)
    for i in range(grid_x.shape[0]):
        for j in range(grid_x.shape[1]):
            if not hull.contains(Point(grid_x[i, j], grid_y[i, j])):
                mask[i, j] = True
    grid_z_masked = np.ma.masked_where(mask, grid_z)

    # -------------------------------------------------------------------------
    # Plot Two-Panel Regional Basemap + Interpolated Net-Pay Contour Map
    # -------------------------------------------------------------------------
    fig, (ax_ab, ax_map) = plt.subplots(
        1, 2, figsize=(15.5, 8.0), gridspec_kw={"width_ratios": [1.0, 1.9], "wspace": 0.16}
    )
    fig.patch.set_facecolor("white")

    # Left panel: Alberta Regional Locator Map (GeoPandas)
    layers_utm["alberta"].plot(ax=ax_ab, facecolor="#F1F5F9", edgecolor="#334155", linewidth=1.4)
    layers_utm["aosa"].plot(
        ax=ax_ab, facecolor="#FDE68A", edgecolor="#B45309", linewidth=1.2, alpha=0.65, label="Athabasca Oil Sands Area"
    )
    layers_utm["river"].plot(ax=ax_ab, color="#2563EB", linewidth=1.3, alpha=0.8)

    # Study area extent rectangle
    study_box = Polygon(
        [
            (xs.min() - pad_x, ys.min() - pad_y),
            (xs.max() + pad_x, ys.min() - pad_y),
            (xs.max() + pad_x, ys.max() + pad_y),
            (xs.min() - pad_x, ys.max() + pad_y),
        ]
    )
    gpd.GeoSeries([study_box], crs=UTM12N_EPSG).plot(
        ax=ax_ab, facecolor="none", edgecolor="#DC2626", linewidth=2.0
    )
    wells_utm.plot(ax=ax_ab, color="#DC2626", markersize=10, alpha=0.85, zorder=5)

    cities_utm = layers_utm["cities"]
    cities_utm.plot(ax=ax_ab, color="#0F172A", marker="*", markersize=70, zorder=6)
    for _, crow in cities_utm.iterrows():
        ax_ab.text(
            crow.geometry.x + 15000,
            crow.geometry.y + 8000,
            crow["name"],
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    ax_ab.set_title("Alberta Regional Context\n(NAD83 / UTM Zone 12N)", fontsize=10.5, fontweight="bold", pad=10)
    ax_ab.set_xlabel("Easting (km)")
    ax_ab.set_ylabel("Northing (km)")
    ax_ab.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax_ab.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:.0f}"))
    ax_ab.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y / 1000:.0f}"))
    ax_ab.grid(True, linestyle=":", alpha=0.45)

    # Right panel: Detailed Athabasca Net-Pay Isopach Contour Map
    layers_utm["aosa"].plot(ax=ax_map, facecolor="#FAF8F5", edgecolor="#CBD5E1", linewidth=1.0)

    levels = np.linspace(0.0, max(np.ceil(float(zs.max()) / 4.0) * 4.0, 20.0), 11)
    cf = ax_map.contourf(grid_x, grid_y, grid_z_masked, levels=levels, cmap="YlOrBr", alpha=0.82)
    cs = ax_map.contour(grid_x, grid_y, grid_z_masked, levels=levels, colors="#451A03", linewidths=0.75, alpha=0.75)
    ax_map.clabel(cs, inline=True, fontsize=8, fmt="%.0f m")

    # Overlay Athabasca River & Fort McMurray
    layers_utm["river"].plot(ax=ax_map, color="#1D4ED8", linewidth=2.0, alpha=0.75, label="Athabasca River", zorder=4)
    ft_mcm = cities_utm[cities_utm["name"] == "Fort McMurray"]
    ft_mcm.plot(ax=ax_map, color="#111827", marker="*", markersize=160, zorder=7, label="Fort McMurray")
    for _, crow in ft_mcm.iterrows():
        ax_map.text(
            crow.geometry.x + 2200,
            crow.geometry.y + 1800,
            "Fort McMurray",
            fontsize=9.5,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#94A3B8", alpha=0.88),
            zorder=8,
        )

    # Plot wells styled by QA status
    status_styles = {
        "PASS": ("o", "#15803D", "Well — QA PASS"),
        "WARN": ("^", "#D97706", "Well — QA WARN"),
        "FAIL": ("s", "#DC2626", "Well — QA FAIL"),
    }
    for status, (marker, color, label) in status_styles.items():
        sub = wells_utm[wells_utm["qa_status"] == status]
        if not sub.empty:
            sub.plot(
                ax=ax_map,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.9,
                markersize=68,
                zorder=6,
                label=label,
            )

    # Annotate net-pay thickness next to each well
    for _, wrow in wells_utm.iterrows():
        ax_map.text(
            wrow.geometry.x + 1500,
            wrow.geometry.y - 1600,
            f"{wrow['net_pay_m']:.1f}m",
            fontsize=7.5,
            fontweight="bold",
            color="#1E293B",
            zorder=7,
        )

    ax_map.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
    ax_map.set_ylim(ys.min() - pad_y, ys.max() + pad_y)
    ax_map.set_xlabel("Easting (km, NAD83 / UTM 12N)", fontweight="bold")
    ax_map.set_ylabel("Northing (km, NAD83 / UTM 12N)", fontweight="bold")
    ax_map.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax_map.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:.0f}"))
    ax_map.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y / 1000:.0f}"))
    ax_map.set_title(
        "McMurray–Wabiskaw Net-Pay Isopach Contour Map (Athabasca Oil Sands)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax_map.grid(True, linestyle=":", alpha=0.5)
    ax_map.legend(loc="upper right", fontsize=8.5, framealpha=0.93)

    # North Arrow
    ax_map.annotate(
        "N",
        xy=(0.05, 0.94),
        xytext=(0.05, 0.84),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=2.0),
    )

    # Scale bar (20 km)
    sb_x0 = xs.min() - pad_x * 0.55
    sb_y0 = ys.min() - pad_y * 0.65
    ax_map.plot([sb_x0, sb_x0 + 20000], [sb_y0, sb_y0], color="#0F172A", linewidth=3.0)
    ax_map.text(sb_x0 + 10000, sb_y0 + 1800, "20 km", ha="center", fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(cf, ax=ax_map, fraction=0.042, pad=0.02)
    cbar.set_label("Interpolated Net Pay Thickness (m)", fontweight="bold")

    fig.suptitle(
        "Alberta Oil Sands Subsurface Net-Pay Mapping & Well QA Status (GeoPandas + SciPy RBF)",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(top=0.85, bottom=0.09, left=0.06, right=0.93)

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=220)
    plt.close(fig)

    return {
        "map_figure": figure_path,
        "wells_geojson": wells_geojson,
    }
