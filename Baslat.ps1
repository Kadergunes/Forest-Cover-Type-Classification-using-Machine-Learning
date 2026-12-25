$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
    if (-not (Test-Path -LiteralPath $python)) {
        throw "Python 3.13 ortami bulunamadi. README.md dosyasindaki kurulum adimlarini izleyin."
    }
    $env:MPLCONFIGDIR = Join-Path $PSScriptRoot "cache/mpl"
    $env:NUMBA_CACHE_DIR = Join-Path $PSScriptRoot "cache/numba"
    & $python -B -X utf8 -m streamlit run app.py --server.port 8501
} finally {
    Pop-Location
}
