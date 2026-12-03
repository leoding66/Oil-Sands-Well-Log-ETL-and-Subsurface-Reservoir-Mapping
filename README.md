# Alberta Oil Sands Well Log ETL & Subsurface Spatial Analysis

Open-source geoscience pipeline for automated `.LAS` well log quality assurance, normalized PostgreSQL storage, leak-free `GroupKFold` lithology classification, Excel QA exception reporting, and GeoPandas subsurface net-pay mapping across the Athabasca Oil Sands Area (McMurray Formation & Wabiskaw Member).

## Stack

- **Well Log Parsing & QA**: `lasio`, `welly` (`welly.Project`, `welly.quality`)
- **Machine Learning & Petrophysics**: `pandas`, `numpy`, `scipy`, `scikit-learn` (`RandomForestClassifier` + `GroupKFold` by UWI)
- **Relational Database**: **PostgreSQL** (`SQLAlchemy 2.0` + `psycopg` v3, normalized schema & SQL analytical views in `sql/schema.sql`)
- **QA Exception Reporting**: `openpyxl` + `pandas` formatted multi-sheet `.xlsx` report
- **Subsurface Visualization & GIS**: `Matplotlib` (multi-track wireline logs + stratigraphic cross-sections) & **`GeoPandas`** (NAD83 / UTM 12N Alberta basemap + RBF-interpolated net-pay isopach contours + GeoJSON export)

## Project Structure

```text
├── docker-compose.yml               # PostgreSQL 16 service with auto-applied schema
├── sql/schema.sql                   # Normalized PostgreSQL tables, indexes, and views
├── run_pipeline.py                  # Convenience CLI entry point
├── src/oilsands_qa/
│   ├── config.py                    # Paths, CWLS aliases/units, QA & net-pay cutoffs
│   ├── cli.py                       # CLI commands (generate-sample, run-all, data-sources)
│   ├── data/
│   │   ├── ags_loader.py            # AGS SPE 006 & Open Alberta stratigraphic/core loaders
│   │   └── synthetic_las.py         # 24-well Athabasca Oil Sands .LAS 2.0 generator
│   ├── qa/
│   │   ├── parser.py                # lasio header/curve parser & welly.Project loader
│   │   └── quality.py               # welly.quality automated QA checks
│   ├── db/
│   │   └── database.py              # PostgreSQL repository (idempotent upserts & views)
│   ├── ml/
│   │   ├── petrophysics.py          # Curve cleaning, VSH, PHID/PHIE, Archie SW, net pay
│   │   └── lithology.py             # Random Forest with strict GroupKFold(group=UWI)
│   ├── reporting/
│   │   └── excel_report.py          # Multi-sheet styled .xlsx QA exception report
│   └── viz/
│       ├── well_plots.py            # Multi-track wireline logs & SW-NE cross-section
│       └── maps.py                  # GeoPandas Alberta map & net-pay contour map
└── tests/test_pipeline.py           # Automated unit & PostgreSQL integration tests
```

## Quick Start

### 1. Create virtual environment & install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Start PostgreSQL

**Option A — Docker Compose (recommended):**
```powershell
copy .env.example .env
docker compose up -d
```

**Option B — Portable Local PostgreSQL (no Docker or admin rights needed):**
```powershell
.\scripts\manage_local_postgres.ps1 start
```
(Stop when finished with `.\scripts\manage_local_postgres.ps1 stop`.)

**Option C — Existing PostgreSQL installation:**
Create a database named `oilsands_qa` and set `DATABASE_URL` in `.env`:
```env
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/oilsands_qa
```

### 3. Run the End-to-End Pipeline

```powershell
.\.venv\Scripts\python.exe run_pipeline.py run-all
```

If `data/raw/las/` is empty, the pipeline automatically generates a 24-well Athabasca Oil Sands `.LAS 2.0` dataset (with realistic McMurray channel pay trends and intentional QA defects across 7 wells), runs `welly.quality`, populates PostgreSQL, trains the `GroupKFold` Random Forest classifier, and generates all reports and maps.

### 4. Plugging in Real Public Alberta Data

Run `python run_pipeline.py data-sources` to view official links:
- **AGS Special Report 6 (SPE 006)**: `https://ags.aer.ca/publication/spe-006` (2,193 McMurray/Wabiskaw wells, ~750 cored)
- **Alberta Open Government Portal**: `https://open.alberta.ca/opendata/45114050-0aff-444a-932d-1a9478a1d503` (Athabasca Oil Sands stratigraphic & lithological picks)

Then point the CLI at your downloaded files:
```powershell
.\.venv\Scripts\python.exe run_pipeline.py run-all `
  --las-dir path\to\your_las_files `
  --picks-file path\to\stratigraphic_picks.csv `
  --core-file path\to\core_lithology.csv
```

## Outputs Generated

| Artifact | Path |
|---|---|
| Formatted Excel QA Exception Report | `outputs/reports/well_log_qa_report.xlsx` |
| GeoPandas Alberta Net-Pay Isopach Map | `outputs/figures/alberta_net_pay_map.png` |
| GeoJSON Well Vector Layer | `outputs/gis/athabasca_wells.geojson` |
| Multi-Track Wireline Logs (Top Pay & Flagged) | `outputs/figures/well_log_*.png` |
| SW–NE Stratigraphic Cross-Section | `outputs/figures/stratigraphic_cross_section.png` |
| GroupKFold ML Confusion Matrix & Feature Importance | `outputs/figures/ml_groupkfold_diagnostics.png` |
| Trained Random Forest Model & CV Metrics | `outputs/models/lithology_rf_groupkfold.joblib`, `cv_metrics.json` |

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
