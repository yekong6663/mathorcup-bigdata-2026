# 本仓库专属Conda环境

本目录管理环境。2026-10-24用户启动第一问实施，已在专属环境安装数据处理与基础建模依赖；模型代码位于同级数据处理、评分预测和验证目录。

**已创建并核验**：Python 3.12.15、Conda 26.9.4。以隔离模式检查了解释器前缀与搜索路径，用户级site-packages关闭；初建时未安装建模依赖；当前依赖及隔离状态见新增 `第一问环境核验.json`。详见[环境核验记录](环境核验记录.json)。

| 项目 | 统一位置 |
|---|---|
| 项目环境 | 仓库根目录下`代码/.conda/envs/mathorcup2026/` |
| 包下载缓存 | `代码/.conda/pkgs/` |
| 引导工具与下载包 | `代码/.conda/bootstrap/`、`代码/.conda/downloads/` |
| 临时文件与其他缓存 | `代码/.conda/tmp/`、`代码/.conda/cache/` |
| 环境声明 | 本目录`environment.yml` |
| Windows精确包清单 | 本目录`explicit-win-64.txt`，含公开下载URL与SHA-256 |
| 历史审计依赖 | 本目录`历史审计依赖.txt`，仅记录旧运行环境，当前不自动安装 |

`代码/.conda/`整体由Git忽略。环境的实际创建与核验结果以本目录核验记录为准，单有YAML文件不等于创建成功。

环境使用Conda管理，当前已安装第一问所需NumPy、pandas、SciPy、scikit-learn、openpyxl、matplotlib-base、joblib及threadpoolctl，BLAS使用OpenBLAS。使用独立前缀，不向系统Python或共享base安装项目依赖。

机器未找到可用的既有Conda安装，因此使用[Conda官方独立引导工具](https://github.com/conda/conda-standalone)创建前缀环境，再使用该环境内的常规Conda管理器。引导包来自conda-forge，并与发布元数据的SHA-256核对；此工具只是建立环境的基础设施，与本届解题资料无关。

后续使用时，从仓库根目录明确设置当前进程的环境与缓存路径：

```powershell
$projectRoot = (Get-Location).Path
$projectRuntime = Join-Path $projectRoot '代码\.conda'
$projectEnv = Join-Path $projectRuntime 'envs\mathorcup2026'
$env:CONDA_PKGS_DIRS = Join-Path $projectRuntime 'pkgs'
$env:CONDA_ENVS_PATH = Join-Path $projectRuntime 'envs'
$env:CONDA_REGISTER_ENVS = 'false'
$env:TEMP = Join-Path $projectRuntime 'tmp'
$env:TMP = $env:TEMP
$env:XDG_CACHE_HOME = Join-Path $projectRuntime 'cache'
$env:PIP_CACHE_DIR = Join-Path $projectRuntime 'cache\pip'
$env:PYTHONNOUSERSITE = '1'

# 检查专属解释器；运行第一问可使用代码/A题/运行第一问.ps1。
& (Join-Path $projectEnv 'python.exe') -s --version
```

以上变量只影响当前PowerShell进程；不改用户/系统PATH，不运行`conda init`，不修改全局Shell配置。后续依赖管理通过环境内Python的`-m conda`或Conda入口，并始终指定本仓库前缀；不要执行没有明确目标的全局`pip install`。

跨机器复建使用`environment.yml`重新求解，精确复建则使用成功创建后导出的显式包清单。路径可因仓库位置改变，仓库内集中管理的约定不变。Conda的前缀环境用法参考[官方create文档](https://docs.conda.io/projects/conda/en/stable/commands/create.html)。

## 第二问公开数据依赖恢复

第二问身份/化学来源核查需要作者的原始补充XLSX。该文件由Git忽略，但来源记录已纳入版本管理。从新克隆仓库重跑前，使用专属解释器执行：

```powershell
& '代码/.conda/envs/mathorcup2026/python.exe' -s -X utf8 '代码/A题/数据处理/获取原始补充数据.py'
```

存在则核对大小及SHA-256；不存在则从固定Zenodo来源下载；不匹配则停止，不覆盖已有文件。加`--verify-download`可独立重下载核验。本轮该分支实际通过。下载暂存只使用`代码/.conda/tmp`，数据本体恢复到既定的`学习/A题原始数据核验/`。原始数据权利归原作者。
