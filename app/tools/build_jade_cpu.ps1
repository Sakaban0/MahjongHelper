param([string]$Zig = 'zig')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$obj = Join-Path ([System.IO.Path]::GetTempPath()) ("jade-" + [guid]::NewGuid() + ".obj")
try {
    & $Zig c++ -target x86_64-windows-gnu -std=c++17 -O3 -ffreestanding -fno-stack-protector -fno-exceptions -fno-rtti -c "$PSScriptRoot/jade_cpu.cpp" -o $obj
    if ($LASTEXITCODE) { throw 'Compilation failed' }
    & $Zig lld-link /dll /noentry /nodefaultlib /noimplib "/out:$root/mahjong_helper/jade_cpu.dll" $obj
    if ($LASTEXITCODE) { throw 'Linking failed' }
} finally {
    if (Test-Path -LiteralPath $obj) { Remove-Item -LiteralPath $obj }
}
