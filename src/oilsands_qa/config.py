"""Central configuration for the Alberta Oil Sands Well Log QA pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class PipelineConfig:
    """Paths, database URI, petrophysical cutoffs, and QA thresholds."""

    project_root: Path = PROJECT_ROOT
    las_dir: Path = PROJECT_ROOT / os.getenv("LAS_DIR", "data/raw/las")
    picks_file: Path = PROJECT_ROOT / os.getenv("PICKS_FILE", "data/raw/stratigraphic_picks.csv")
    core_lithology_file: Path = PROJECT_ROOT / os.getenv(
        "CORE_LITHOLOGY_FILE", "data/raw/core_lithology.csv"
    )
    output_dir: Path = PROJECT_ROOT / os.getenv("OUTPUT_DIR", "outputs")
    schema_sql_path: Path = PROJECT_ROOT / "sql" / "schema.sql"
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/oilsands_qa",
    )

    # McMurray / Wabiskaw petrophysical net-pay cutoffs
    gr_clean_sand: float = 20.0      # GAPI
    gr_shale: float = 115.0          # GAPI
    rho_matrix: float = 2.65         # g/cc (quartz sand)
    rho_fluid: float = 1.00          # g/cc (water/bitumen effective fluid)
    vsh_cutoff: float = 0.35         # max shale volume for net sand
    phie_cutoff: float = 0.15        # min effective porosity for net pay
    resd_pay_cutoff: float = 10.0    # min deep resistivity (ohm-m) for bitumen pay
    sw_pay_cutoff: float = 0.50      # max Archie water saturation for net pay

    # Automated QA thresholds
    warn_missing_pct: float = 5.0
    fail_missing_pct: float = 12.0
    max_flat_run: int = 8

    @property
    def reports_dir(self) -> Path:
        return self.output_dir / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def models_dir(self) -> Path:
        return self.output_dir / "models"

    @property
    def gis_dir(self) -> Path:
        return self.output_dir / "gis"

    def ensure_directories(self) -> None:
        for path in (
            self.las_dir,
            self.output_dir,
            self.reports_dir,
            self.figures_dir,
            self.models_dir,
            self.gis_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


# Standard curve mnemonic aliases and canonical units (Alberta / CWLS conventions)
CURVE_ALIASES: dict[str, tuple[str, ...]] = {
    "GR": ("GR", "GRC", "GAMMA", "SGR", "CGR", "GR_EDTC"),
    "RESD": ("RESD", "ILD", "RT", "LLD", "AT90", "RDEP", "HDRS"),
    "RHOB": ("RHOB", "RHOZ", "DEN", "ZDEN", "BDEN"),
    "NPHI": ("NPHI", "TNPH", "NPOR", "CNL", "PHIN"),
    "SP": ("SP", "SSP"),
    "CALI": ("CALI", "CAL", "HCAL", "CALS"),
}

CANONICAL_UNITS: dict[str, tuple[str, ...]] = {
    "GR": ("GAPI", "API"),
    "RESD": ("OHMM", "OHM.M", "OHM-M"),
    "RHOB": ("G/C3", "G/CM3", "G/CC", "K/M3"),
    "NPHI": ("V/V", "DEC", "M3/M3"),
    "SP": ("MV",),
    "CALI": ("MM", "IN"),
}

# Physically valid sensor bounds for Athabasca Oil Sands wireline logs
CURVE_VALID_RANGES: dict[str, tuple[float, float]] = {
    "GR": (0.0, 220.0),
    "RESD": (0.2, 2000.0),
    "RHOB": (1.60, 3.00),
    "NPHI": (-0.05, 0.70),
    "SP": (-200.0, 100.0),
    "CALI": (100.0, 500.0),
}

LITHOLOGY_CLASSES: tuple[str, ...] = (
    "Oil Sand",
    "Water Sand",
    "IHS / Shaly Sand",
    "Shale / Mudstone",
    "Carbonate / Basement",
)

LITHOLOGY_COLORS: dict[str, str] = {
    "Oil Sand": "#F4B400",           # Bitumen-rich channel sand (amber/gold)
    "Water Sand": "#6EC6FF",         # Lean / water-bearing sand (light blue)
    "IHS / Shaly Sand": "#C8A951",   # Inclined heterolithic strata (tan/olive)
    "Shale / Mudstone": "#6E7B8B",   # Clearwater / mud plug shale (slate grey)
    "Carbonate / Basement": "#8E7CC3",  # Devonian Waterways limestone (lavender)
}
