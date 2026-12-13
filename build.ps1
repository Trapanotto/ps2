# Builds the PS2 core for the browser and copies it into web/.
# Requires PowerShell 7 and cargo with the wasm32-unknown-unknown target.

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Assert-LastExit([string]$step) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FEHLER: '$step' ist fehlgeschlagen (Exit-Code $LASTEXITCODE)." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Host '==> cargo build --release --target wasm32-unknown-unknown' -ForegroundColor Cyan
cargo build --release --target wasm32-unknown-unknown
Assert-LastExit 'cargo build'

$wasmSrc = Join-Path $PSScriptRoot 'target/wasm32-unknown-unknown/release/ps2_core.wasm'
if (-not (Test-Path -LiteralPath $wasmSrc)) {
    Write-Host "FEHLER: $wasmSrc wurde nicht erzeugt." -ForegroundColor Red
    exit 1
}
$wasmDst = Join-Path $PSScriptRoot 'web/ps2_core.wasm'
Copy-Item -LiteralPath $wasmSrc -Destination $wasmDst -Force
Write-Host "==> kopiert: $wasmDst" -ForegroundColor Green

if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'examples/gen_demo.rs')) {
    Write-Host '==> cargo run --release --example gen_demo' -ForegroundColor Cyan
    cargo run --release --example gen_demo
    Assert-LastExit 'cargo run --example gen_demo'
}

Write-Host ''
Write-Host 'Build fertig. Server starten mit:' -ForegroundColor Green
Write-Host '    node web/serve.mjs'
Write-Host 'Danach im Browser http://localhost:8080/ öffnen (Port ggf. als Argument angeben: node web/serve.mjs 9000).'
