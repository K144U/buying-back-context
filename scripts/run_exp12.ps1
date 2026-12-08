# Exp 1 (capacity, llama-bench) then Exp 2 (KL), one after another, alone on the GPU.
# Each script skips finished work, so this can be restarted safely. Stops at the first failure.
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
foreach ($s in @("03_kv_capacity.py", "04_bench.py", "05_kl.py")) {
    Write-Output "=== $s start $(Get-Date -Format HH:mm:ss)"
    & $py "scripts\$s"
    if ($LASTEXITCODE -ne 0) { Write-Output "FAILED: $s"; exit 1 }
    Write-Output "=== $s done $(Get-Date -Format HH:mm:ss)"
}
Write-Output "EXP12 DONE"
