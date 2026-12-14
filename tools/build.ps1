# build.ps1 — 在 Windows 上构建并跑测试
#
# 为什么需要这个脚本：Ninja 靠 cl.exe 的输出（"Note: including file:"）记录
# 头文件依赖，中文 locale 下这行是“注意: 包含文件:”，Ninja 解析不到，于是改了
# .hpp 也不会重编。把 VSLANG 固定成 1033（英文）之后依赖跟踪就正常了，不必再
# 手动刷新 .cpp 的时间戳。
#
# 用法：
#   .\tools\build.ps1                # 增量构建 + ctest
#   .\tools\build.ps1 -Target opencal_tests
#   .\tools\build.ps1 -BuildDir build -Configure   # 首次配置

param(
    [string]$BuildDir = "build-ci",
    [string]$Target = "",
    [switch]$Configure,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

# cl.exe 的输出语言：必须是英文，否则 Ninja 记不到头文件依赖
$env:VSLANG = "1033"

# 不依赖 vcvars 的显式工具链路径（脚本会在仓库根目录之外的 CI 上复用同样的值）
$msvc = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.51.36231"
$sdkRoot = "C:\Program Files (x86)\Windows Kits\10"
$sdk = "10.0.26100.0"
if (Test-Path $msvc) {
    $env:INCLUDE = "$msvc\include;$sdkRoot\Include\$sdk\ucrt;$sdkRoot\Include\$sdk\um;$sdkRoot\Include\$sdk\shared;$sdkRoot\Include\$sdk\winrt"
    $env:LIB = "$msvc\lib\x64;$sdkRoot\Lib\$sdk\ucrt\x64;$sdkRoot\Lib\$sdk\um\x64"
    # rc.exe / mt.exe 在 SDK 的 bin 下，配置阶段要能找到它们
    $env:PATH = "$msvc\bin\Hostx64\x64;$sdkRoot\bin\$sdk\x64;$env:PATH"
}

# MS-MPI 的 SDK 不在 Windows SDK 里：find_package(MPI) 只认这两个目录，
# mpiexec 又装在另一个路径下，ctest 跑多进程用例时要能找到它
$mpiSdk = "C:\Program Files (x86)\Microsoft SDKs\MPI"
$mpiBin = "C:\Program Files\Microsoft MPI\Bin"
if (Test-Path $mpiSdk) {
    $env:INCLUDE = "$env:INCLUDE;$mpiSdk\Include"
    $env:LIB = "$env:LIB;$mpiSdk\Lib\x64"
}
if (Test-Path $mpiBin) { $env:PATH = "$env:PATH;$mpiBin" }

$root = Split-Path -Parent $PSScriptRoot

if ($Configure) {
    cmake -S $root -B (Join-Path $root $BuildDir) -G Ninja -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$buildArgs = @("--build", (Join-Path $root $BuildDir))
if ($Target) { $buildArgs += @("--target", $Target) }
cmake @buildArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipTests) {
    ctest --test-dir (Join-Path $root $BuildDir) --output-on-failure
}
exit $LASTEXITCODE
