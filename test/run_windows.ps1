# Keep UTF-8 local to this Python process, including TorchInductor templates.
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    python -X utf8 -m pytest @args
    $result = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $result
