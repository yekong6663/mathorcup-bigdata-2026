param([string]$ConfigFile, [switch]$GraphOnly)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$projectRuntime = Join-Path $projectRoot '代码/.conda'
$projectEnv = Join-Path $projectRuntime 'envs/mathorcup2026'
$env:CONDA_PKGS_DIRS = Join-Path $projectRuntime 'pkgs'
$env:CONDA_ENVS_PATH = Join-Path $projectRuntime 'envs'
$env:CONDA_REGISTER_ENVS = 'false'
$env:TEMP = Join-Path $projectRuntime 'tmp'
$env:TMP = $env:TEMP
$env:XDG_CACHE_HOME = Join-Path $projectRuntime 'cache'
$env:MPLCONFIGDIR = Join-Path $projectRuntime 'cache/matplotlib'
$env:PIP_CACHE_DIR = Join-Path $projectRuntime 'cache/pip'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$arguments = @('-s', (Join-Path $PSScriptRoot '运行第二问.py'))
if($ConfigFile){ $arguments += @('--config', $ConfigFile) }
if($GraphOnly){ $arguments += '--graph-only' }
& (Join-Path $projectEnv 'python.exe') @arguments
if($LASTEXITCODE -ne 0){ throw "第二问命令执行失败，退出码：$LASTEXITCODE" }
