$python = ".\\venv\\Scripts\\python.exe"
$script = "trustfedpc.py"
foreach ($id in 10..18) {
    Write-Host "=== LAUNCHING RUN $id / 18 ==="
    & $python $script --run_id $id
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Run $id failed, stopping."
        exit $LASTEXITCODE
    }
    Write-Host "=== Run $id complete. ==="
}
Write-Host "All runs 10-18 complete."
