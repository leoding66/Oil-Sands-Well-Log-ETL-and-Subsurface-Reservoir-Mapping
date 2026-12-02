-- =============================================================================
-- Alberta Oil Sands Well Log QA & Subsurface Lithology Mapper
-- Normalized PostgreSQL Relational Schema
-- =============================================================================

CREATE TABLE IF NOT EXISTS wells (
    well_id             SERIAL PRIMARY KEY,
    uwi                 VARCHAR(40) NOT NULL UNIQUE,
    well_name           VARCHAR(120) NOT NULL,
    operator            VARCHAR(120),
    field               VARCHAR(100) DEFAULT 'ATHABASCA OIL SANDS',
    province            VARCHAR(50) DEFAULT 'ALBERTA',
    country             VARCHAR(50) DEFAULT 'CANADA',
    latitude            DOUBLE PRECISION NOT NULL CHECK (latitude BETWEEN 49.0 AND 60.5),
    longitude           DOUBLE PRECISION NOT NULL CHECK (longitude BETWEEN -120.5 AND -109.5),
    kb_elev_m           DOUBLE PRECISION,
    start_depth_m       DOUBLE PRECISION NOT NULL,
    stop_depth_m        DOUBLE PRECISION NOT NULL CHECK (stop_depth_m > start_depth_m),
    step_m              DOUBLE PRECISION NOT NULL CHECK (step_m > 0),
    depth_unit          VARCHAR(16) NOT NULL DEFAULT 'M',
    log_date            DATE,
    source_file         VARCHAR(255) NOT NULL,
    qa_status           VARCHAR(16) NOT NULL DEFAULT 'PENDING'
                            CHECK (qa_status IN ('PENDING', 'PASS', 'WARN', 'FAIL')),
    completeness_pct    DOUBLE PRECISION DEFAULT 0.0
                            CHECK (completeness_pct BETWEEN 0.0 AND 100.0),
    flagged_checks_cnt  INTEGER NOT NULL DEFAULT 0 CHECK (flagged_checks_cnt >= 0),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS well_curves (
    curve_id            SERIAL PRIMARY KEY,
    well_id             INTEGER NOT NULL REFERENCES wells(well_id) ON DELETE CASCADE,
    mnemonic            VARCHAR(32) NOT NULL,
    standard_mnemonic   VARCHAR(32) NOT NULL,
    unit                VARCHAR(32),
    expected_unit       VARCHAR(32),
    unit_mismatch       BOOLEAN NOT NULL DEFAULT FALSE,
    sample_count        INTEGER NOT NULL CHECK (sample_count >= 0),
    missing_count       INTEGER NOT NULL CHECK (missing_count >= 0),
    missing_pct         DOUBLE PRECISION NOT NULL CHECK (missing_pct BETWEEN 0.0 AND 100.0),
    min_val             DOUBLE PRECISION,
    max_val             DOUBLE PRECISION,
    mean_val            DOUBLE PRECISION,
    std_val             DOUBLE PRECISION,
    UNIQUE (well_id, mnemonic)
);

CREATE TABLE IF NOT EXISTS qa_flags (
    flag_id             SERIAL PRIMARY KEY,
    well_id             INTEGER NOT NULL REFERENCES wells(well_id) ON DELETE CASCADE,
    curve_mnemonic      VARCHAR(32) NOT NULL,
    check_name          VARCHAR(64) NOT NULL,
    severity            VARCHAR(16) NOT NULL CHECK (severity IN ('INFO', 'WARN', 'FAIL')),
    passed              BOOLEAN NOT NULL,
    metric_value        DOUBLE PRECISION,
    details             TEXT,
    checked_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS stratigraphic_picks (
    pick_id             SERIAL PRIMARY KEY,
    well_id             INTEGER NOT NULL REFERENCES wells(well_id) ON DELETE CASCADE,
    formation_name      VARCHAR(80) NOT NULL,
    top_depth_m         DOUBLE PRECISION NOT NULL,
    base_depth_m        DOUBLE PRECISION CHECK (base_depth_m IS NULL OR base_depth_m >= top_depth_m),
    source              VARCHAR(80) NOT NULL DEFAULT 'AGS_SPE006',
    UNIQUE (well_id, formation_name)
);

CREATE TABLE IF NOT EXISTS lithology_predictions (
    pred_id             BIGSERIAL PRIMARY KEY,
    well_id             INTEGER NOT NULL REFERENCES wells(well_id) ON DELETE CASCADE,
    depth_m             DOUBLE PRECISION NOT NULL,
    gr_gapi             DOUBLE PRECISION,
    res_ohmm            DOUBLE PRECISION,
    rhob_gcc            DOUBLE PRECISION,
    nphi_vv             DOUBLE PRECISION,
    vsh                 DOUBLE PRECISION,
    phie                DOUBLE PRECISION,
    sw                  DOUBLE PRECISION,
    true_lithology      VARCHAR(40),
    predicted_lithology VARCHAR(40) NOT NULL,
    pred_confidence     DOUBLE PRECISION CHECK (pred_confidence BETWEEN 0.0 AND 1.0),
    is_net_pay          BOOLEAN NOT NULL DEFAULT FALSE,
    model_version       VARCHAR(64) NOT NULL DEFAULT 'rf_groupkfold_v1',
    UNIQUE (well_id, depth_m)
);

CREATE TABLE IF NOT EXISTS net_pay_summary (
    summary_id          SERIAL PRIMARY KEY,
    well_id             INTEGER NOT NULL REFERENCES wells(well_id) ON DELETE CASCADE,
    formation_name      VARCHAR(80) NOT NULL DEFAULT 'McMurray-Wabiskaw',
    gross_thickness_m   DOUBLE PRECISION NOT NULL CHECK (gross_thickness_m >= 0),
    net_sand_m          DOUBLE PRECISION NOT NULL CHECK (net_sand_m >= 0),
    net_pay_m           DOUBLE PRECISION NOT NULL CHECK (net_pay_m >= 0),
    net_to_gross        DOUBLE PRECISION NOT NULL CHECK (net_to_gross BETWEEN 0.0 AND 1.0),
    avg_porosity        DOUBLE PRECISION,
    avg_vshale          DOUBLE PRECISION,
    avg_sw              DOUBLE PRECISION,
    dominant_lithology  VARCHAR(40),
    UNIQUE (well_id, formation_name)
);

-- Indexes for fast analytical & spatial queries
CREATE INDEX IF NOT EXISTS idx_wells_uwi ON wells(uwi);
CREATE INDEX IF NOT EXISTS idx_wells_qa_status ON wells(qa_status);
CREATE INDEX IF NOT EXISTS idx_well_curves_well_id ON well_curves(well_id);
CREATE INDEX IF NOT EXISTS idx_qa_flags_well_passed ON qa_flags(well_id, passed);
CREATE INDEX IF NOT EXISTS idx_strat_picks_well_formation ON stratigraphic_picks(well_id, formation_name);
CREATE INDEX IF NOT EXISTS idx_lith_pred_well_depth ON lithology_predictions(well_id, depth_m);
CREATE INDEX IF NOT EXISTS idx_net_pay_well ON net_pay_summary(well_id);

-- Analytical Views
CREATE OR REPLACE VIEW vw_qa_exception_summary AS
SELECT
    w.uwi,
    w.well_name,
    w.field,
    w.qa_status,
    w.completeness_pct,
    ROUND((100.0 - w.completeness_pct)::NUMERIC, 2) AS missing_depth_pct,
    w.flagged_checks_cnt,
    COUNT(f.flag_id) FILTER (WHERE NOT f.passed AND f.severity = 'FAIL') AS fail_flag_count,
    COUNT(f.flag_id) FILTER (WHERE NOT f.passed AND f.severity = 'WARN') AS warn_flag_count,
    STRING_AGG(DISTINCT f.check_name || ':' || f.curve_mnemonic, ', ' ORDER BY f.check_name || ':' || f.curve_mnemonic)
        FILTER (WHERE NOT f.passed) AS failed_checks
FROM wells w
LEFT JOIN qa_flags f ON f.well_id = w.well_id
GROUP BY w.well_id;

CREATE OR REPLACE VIEW vw_well_net_pay_geo AS
SELECT
    w.uwi,
    w.well_name,
    w.latitude,
    w.longitude,
    w.kb_elev_m,
    w.qa_status,
    w.completeness_pct,
    n.formation_name,
    n.gross_thickness_m,
    n.net_sand_m,
    n.net_pay_m,
    n.net_to_gross,
    n.avg_porosity,
    n.avg_vshale,
    n.avg_sw,
    n.dominant_lithology
FROM wells w
JOIN net_pay_summary n ON n.well_id = w.well_id;
