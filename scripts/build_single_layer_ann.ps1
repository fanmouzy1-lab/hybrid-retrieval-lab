$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$src = Join-Path $root "cpp\single_layer_ann.cpp"
$binDir = Join-Path $root "bin"
$out = Join-Path $binDir "single_layer_ann.exe"

New-Item -ItemType Directory -Force $binDir | Out-Null

g++ -std=c++17 -O2 -Wall -Wextra -o $out $src

Write-Output "已生成: $out"
