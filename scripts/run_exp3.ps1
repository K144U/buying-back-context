# Exp 3 queue (PLAN.md section 5): for each final model, f16, q8_0, q4_0, then the f16 null rerun
# in a fresh server. 06_belebele.py skips complete runs, so this can be restarted safely.
# Stops at the first failed run (check failure or crash).
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
$models = @("llama32_3b", "qwen25_3b", "phi4_mini")
foreach ($m in $models) {
    foreach ($kv in @("f16", "q8_0", "q4_0")) {
        & $py scripts\06_belebele.py --model $m --kv $kv
        if ($LASTEXITCODE -ne 0) { Write-Output "FAILED: $m $kv"; exit 1 }
    }
    & $py scripts\06_belebele.py --model $m --kv f16 --rerun
    if ($LASTEXITCODE -ne 0) { Write-Output "FAILED: $m f16 rerun"; exit 1 }
}
Write-Output "EXP3 DONE"
