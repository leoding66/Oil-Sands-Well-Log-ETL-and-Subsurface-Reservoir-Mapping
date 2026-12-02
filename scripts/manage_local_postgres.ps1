param(
    [ValidateSet("init", "start", "stop", "status")]
    [string]$Action = "start"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$PgBin = Join-Path $Root ".pgsql\pgsql\bin"
$PgData = Join-Path $Root ".pgdata"
$PgLog = Join-Path $Root ".pgdata\postgres.log"
$Port = 5432

if (-not (Test-Path (Join-Path $PgBin "pg_ctl.exe"))) {
    Write-Error "Portable PostgreSQL binaries not found at $PgBin. Use Docker (docker compose up -d) or extract EDB PostgreSQL 16 binaries into .pgsql\."
}

function Initialize-Cluster {
    if (-not (Test-Path (Join-Path $PgData "PG_VERSION"))) {
        New-Item -ItemType Directory -Force -Path $PgData | Out-Null
        $pwFile = Join-Path $Root ".pgsql\pgpass.tmp"
        Set-Content -Path $pwFile -Value "postgres" -NoNewline
        try {
            & (Join-Path $PgBin "initdb.exe") -D $PgData -U postgres --auth=scram-sha-256 --pwfile=$pwFile -E UTF8
        } finally {
            Remove-Item -Path $pwFile -Force -ErrorAction SilentlyContinue
        }
    }
}

switch ($Action) {
    "init" {
        Initialize-Cluster
        Write-Host "PostgreSQL cluster initialized at $PgData"
    }
    "start" {
        Initialize-Cluster
        & (Join-Path $PgBin "pg_ctl.exe") -D $PgData -l $PgLog -o "-h 127.0.0.1 -p $Port" start
        # Ensure oilsands_qa database exists
        $env:PGPASSWORD = "postgres"
        $exists = & (Join-Path $PgBin "psql.exe") -h 127.0.0.1 -p $Port -U postgres -tAc "SELECT 1 FROM pg_database WHERE datname='oilsands_qa'"
        if ("$exists".Trim() -ne "1") {
            & (Join-Path $PgBin "createdb.exe") -h 127.0.0.1 -p $Port -U postgres oilsands_qa
            Write-Host "Created PostgreSQL database 'oilsands_qa'"
        }
    }
    "stop" {
        & (Join-Path $PgBin "pg_ctl.exe") -D $PgData stop -m fast
    }
    "status" {
        & (Join-Path $PgBin "pg_ctl.exe") -D $PgData status
    }
}
