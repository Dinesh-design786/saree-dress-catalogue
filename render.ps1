param(
    [string]$References = (Join-Path $PSScriptRoot 'references'),
    [string]$Output = (Join-Path $PSScriptRoot 'output'),
    [string]$Masks
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing.Common
$assemblies = @(
    [Drawing.Bitmap].Assembly.Location
    (Get-ChildItem -LiteralPath (Split-Path ([Drawing.Bitmap].Assembly.Location)) -Filter 'System.Private.Windows.*.dll').FullName
    [Drawing.Color].Assembly.Location
    [System.Runtime.InteropServices.Marshal].Assembly.Location
    [System.ComponentModel.Component].Assembly.Location
)
Add-Type -Path (Join-Path $PSScriptRoot 'Catalogue.cs') -ReferencedAssemblies ($assemblies | Select-Object -Unique)
$null = New-Item -ItemType Directory -Force -Path $Output
$maskPath = $null
if ($Masks) {
    $maskPath = (New-Item -ItemType Directory -Force -Path $Masks).FullName
}
[Catalogue]::Run((Resolve-Path $References).Path, (Resolve-Path $Output).Path, $maskPath)



