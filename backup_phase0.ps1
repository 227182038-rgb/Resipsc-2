$srcFiles = @(
    'e:\\resipsc v2 final 1\\results\\final_model.pkl',
    'e:\\resipsc v2 final 1\\results\\model_card.json',
    'e:\\resipsc v2 final 1\\db\\audit.db'
)
$destDir = 'e:\\resipsc v2 final 1\\results\\v2_backup'

# Ensure destination exists
New-Item -ItemType Directory -Force -Path $destDir | Out-Null

# Copy files
foreach ($file in $srcFiles) {
    Copy-Item -Path $file -Destination $destDir -Force
}

# Create manifest with SHA256 hashes
$manifest = @{}
foreach ($file in $srcFiles) {
    $hash = Get-FileHash -Path $file -Algorithm SHA256
    $manifest[$file] = $hash.Hash
}
$manifestPath = Join-Path $destDir 'backup_manifest.json'
$manifest | ConvertTo-Json -Depth 5 | Out-File -FilePath $manifestPath -Encoding utf8

Write-Host "Backup completed. Manifest saved to $manifestPath"
