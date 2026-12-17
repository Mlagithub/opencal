# AGENT.md

## 注释规范

本规范适用于仓库内所有新增或修改的代码注释（C++、CMake、YAML、Python 等）。

### 1. 注释不得引用任何文档

注释必须自包含。禁止以任何形式引用外部或仓库内的文档，例如：

- 不写“详见 / 参见 / 依据《xxx》 / 见 README / 见论文 / 见规范 / 见 issue”。
- 不写文件名、章节号、链接、任务编号作为解释来源。

读者只看代码和注释就应能理解约束，不需要跳转到其他材料。

### 2. 注释解释“为什么”，而不是复述“做什么”

注释的第一性作用是说明代码存在的理由和约束：

- 为什么必须这样实现，为什么不能用更直观的写法。
- 为什么顺序、布局、类型选择是这样，违反会破坏什么。
- 只在代码无法自解释时写；能用命名和结构表达的内容，不要用注释重复。

### 3. 注释只包含与代码意图直接相关的内容

- 不写过程性记录：阶段编号、版本历史、变更人、评审记录、“计划以后再做”。
- 不写与当前行为无关的背景故事、推测或未来规划。
- 不使用“legacy / 新 / 旧 / 临时”这类相对标签描述代码；直接说明该实现承担的职责与约束。

### 示例

```cpp
// 反例：复述代码 + 引用文档 + 过程记录
// 按 XXX 文档第 3 节，这里先临时这样写，后续 t8 再优化
for (int i = 0; i < n; ++i) sum += a[i];

// 正例：解释为什么
// 逐项累加而非调用库函数：该循环在 GPU 端需要保持确定的求值顺序，
// 否则不同设备间的归约结果无法逐位复现。
for (int i = 0; i < n; ++i) sum += a[i];
```

## 算例配置命名与目录规范

本规范适用于 `examples/` 下所有新增或重命名的算例配置。

### 1. 目录按物理域划分

```
examples/<physics>/<geometry>_<dim>_re<Re>[_<dynamics>][_<sgs>][_<wall>].yaml
```

一级目录为物理域：`flow/`、`thermal/`、`multiphase/`，不设其他旁路目录。同一物理域内存在互不兼容的模型族时，在该域下再按模型族分一层，例如 `multiphase/pseudopotential/` 与 `multiphase/phasefield/`。

### 2. 文件名只编码算例身份

token 顺序固定，全小写，下划线分隔：

| token | 取值 |
|---|---|
| `geometry` | `flow/` 用 `cavity` `channel` `cylinder` `sphere` `tgv` `step` `airfoil` `oscillator`（`poiseuille` 归入 `channel`）；其余物理域用各自的几何或场景词，如 `bubble_rise` `dam_break` `circle_droplet` `square_drop` `flat_interface` `droplet_spreading` `rayleigh_taylor` `rayleigh_benard` |
| `dim` | `2d` 或 `3d`，必选 |
| `re` | 驱动流动的无量纲数：等温或相场用 `re100` `re3900` `re8e5`（整数，或尾数加指数，不带正号与小数）；热对流改用 `ra1e5` |
| `dynamics` | `bgk`（默认省略）、`trt`、`mrt`、`cm`、`cumulant` |
| `sgs` | `smag`、`wale`；无亚格子模型时省略 |
| `wall` | `bb`（默认省略）、`ibb`、`cl`、`ibm` |

碰撞算子、亚格子模型与壁面处理会改变物理结果，属于算例身份的一部分，必须进文件名。

### 3. 禁止写入文件名的信息

表示方式（`home` / `pdf`）、网格分辨率（`d16` / `d24`）、域尺寸与展向长度（`long` / `short` / `z4d` / `y16d`）、扰动种子、以及 `calib` / `turb` / `test` / `new` / `old` / `v2` / 日期 / 机器名 / 人名等过程性标签。

这些是单次计算的输入，应通过验证清单的覆盖参数承载；写进文件名会让同一物理算例随每次扫描复制出多份配置，且无法被 runner 统一驱动。

### 4. 约束

- 一个文件只对应一个物理算例；同一算例的不同分辨率、域尺寸、种子必须由覆盖参数生成，不新增文件。
- 不符合本规范的配置直接删除，不为单次实验保留旁路目录。
- 文件名同时决定运行时的算例名与输出目录名，改名必须同步 `tools/run_all_examples.py` 中的算例键、已有基线目录与文档中的复现命令。

## 运行收尾与失败传播

这两条约束横跨观察器、异步写盘队列与 MPI 生命周期；改动其中任一处都必须同时满足。

### 1. 收尾顺序固定为 `drain → 析构本地对象 → MPI_Finalize`

- 实际顺序是：`Simulation::finalize()` 先排空 `AsyncExportQueue`（`drain()`），随后析构本地队列、观察器与装配体，最后由 `MpiEnvironment` 析构触发 `MPI_Finalize`。`drain` 必须在本地对象析构前完成，本地写必须在 `MPI_Finalize` 前完成。
- `MPI_Finalize` 是集合操作，充当跨 rank 的同步点；仓库没有显式的 `MPI_Barrier`，也不存在「先 barrier 再析构」的顺序。不能把 `MPI_Finalize` 当成队列的替代：它不等待本 rank 的后台写盘线程，运行中读取输出必须等 `drain()`。
- PVTI 的实际契约：清单走 `submit_ordered`，各块 piece 走普通 `submit`。`Execution.IOThreads: 1` 时两者共用同一条 FIFO；`IOThreads > 1` 时 piece 在普通通道并行写，清单可能先于部分 piece 可见。这是已知限制，运行中读取输出需等 `drain()` 完成，本次不为它改代码。
- 析构会兜底调用 `finalize()` 且不抛异常；`finalize()` 的收尾结果必须并入 `drain()` 的返回值，中途异常要留下 false，避免后续调用静默返回「收尾成功」而排空从未发生。

### 2. worker 异常必须让运行失败

- 后台 worker 抛出的异常不允许被吞掉：队列记录首个失败（步号 + 消息），`drain()` 在主线程打印带步号的 ERROR 并返回 false，`Simulation::run()` 据此抛出，进程以非零码退出。
- 写失败是双日志：worker 内 `VtkImageSnapshot::write()` 先打带文件路径的 ERROR，`drain()` 再打一条带步号的 ERROR。两条日志都是预期行为，失败与否以 `drain()` 的返回值为准。
- `Fatal` 失败让运行失败；`NonFatal` 记 ERROR 并作废该输出。`NonFatal` 只用于可选输出（例如断点快照），不能用来掩盖正式输出（场快照、CSV、PVTI 清单）的写入失败。
- 禁止只记日志后继续，也禁止丢掉 `write()` 的返回值；不得为了减少日志而抑制 worker 内的路径信息。

## 构建环境

所有构建目录都是 Ninja + `Release` + double 精度。路径按本机实际安装写死，不依赖 vcvars。

| 组件 | 路径 / 版本 |
|---|---|
| CMake | `D:\app\cmake-3.26.2-windows-x86_64\bin\cmake.exe` |
| Ninja | `C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe` |
| MSVC（CPU 构建） | `C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.51.36231`，cl 19.51 |
| MSVC（CUDA 构建） | `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207`，cl 19.44 |
| Windows SDK | `C:\Program Files (x86)\Windows Kits\10`，版本 `10.0.26100.0`（`rc.exe` / `mt.exe` 在其 `bin\x64` 下） |
| CUDA | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5`，nvcc 12.5.82 |
| GPU | RTX 2060 6 GB，`CMAKE_CUDA_ARCHITECTURES=75` |
| MPI 运行 | `C:\Program Files\Microsoft MPI\Bin\mpiexec.exe` |
| MPI SDK | 头 `C:\Program Files (x86)\Microsoft SDKs\MPI\Include`，库 `C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64\msmpi.lib` |

已有构建目录：`build-ci`（CPU，CUDA/MPI 关闭，跑 ctest）、`build_cuda`（CUDA 开、MPI 关、arch 75）、`build_mpi_cuda`（CUDA + MPI，跑多 rank 对拍）、`build_cuda_f32`（CUDA + float）、`build_f32`（CPU + float）。

五条硬约束：

- **CUDA 构建必须用 cl 19.44**。CUDA 12.5 只认到 19.44，用 VS18 的 19.51 会让 `cudafe++` 以 0xC0000005 崩溃；同时 `INCLUDE` 必须指向同一套 14.44 的 STL，混入 14.51 的头会触发 `STL1001: expected MSVC Compiler 19.50 or newer`。CMakeLists 在 `OPENCAL_ENABLE_CUDA=ON` 且 `MSVC_VERSION >= 1950` 时会先探测 nvcc 版本并直接 `FATAL_ERROR`，提示改用本节的 VS2022 工具集或 CUDA 13，避免只剩一句 ACCESS_VIOLATION。
- **MS-MPI 的 SDK 不在 Windows SDK 里**。`find_package(MPI)` 只有在 `INCLUDE` 含 `Microsoft SDKs\MPI\Include`、`LIB` 含 `...\Lib\x64` 时才成功，否则报 `MPI_C_WORKS` 缺失而配置失败。
- **配置阶段 `PATH` 必须有 `rc.exe` / `mt.exe` 所在目录**，否则编译器检查会在生成清单资源时失败。
- **`VSLANG=1033` 必须设置**，否则中文 locale 下 Ninja 读不到 `注意: 包含文件:`，改头文件不会触发重编。
- **不要在 CUDA 构建里用 `tools/build.ps1`**：它固定指向 14.51 工具链，只适用于 CPU 构建。

CPU 构建：

```powershell
.\tools\build.ps1                              # build-ci 增量构建 + ctest
.\tools\build.ps1 -BuildDir build -Configure    # 首次配置
```

预设（推荐，`CMakePresets.json` 已内置下列环境变量，不必手工设置 `INCLUDE`/`LIB`/`PATH`/`VSLANG`）：

```powershell
cmake --preset cpu-release          # CPU + MPI（cl 19.51）
cmake --preset cpu-release-serial   # CPU 无 MPI，与 build-ci 一致
cmake --preset cuda-release         # CUDA + MPI（cl 19.44 + nvcc 12.5，sm_75）
cmake --build --preset cuda-release
ctest --preset cuda-release
```

预设的构建目录是 `build/<preset 名>`，与 `build-ci`/`build_cuda` 等既有目录互不影响。

CUDA 构建（首次配置一次，之后 `cmake --build build_cuda` 即可）：

```powershell
$msvc = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207"
$sdk  = "C:\Program Files (x86)\Windows Kits\10"; $v = "10.0.26100.0"
$env:VSLANG = "1033"
$env:INCLUDE = "$msvc\include;$sdk\Include\$v\ucrt;$sdk\Include\$v\um;$sdk\Include\$v\shared;$sdk\Include\$v\winrt"
$env:LIB = "$msvc\lib\x64;$sdk\Lib\$v\ucrt\x64;$sdk\Lib\$v\um\x64"
$env:PATH = "$msvc\bin\Hostx64\x64;$sdk\bin\$v\x64;$env:PATH"
cmake -S . -B build_cuda -G Ninja `
  -DCMAKE_MAKE_PROGRAM="C:/PROGRA~1/MIB055~1/18/COMMUN~1/Common7/IDE/COMMON~1/MICROS~1/CMake/Ninja/ninja.exe" `
  -DCMAKE_C_COMPILER="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" `
  -DCMAKE_CXX_COMPILER="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" `
  -DCMAKE_BUILD_TYPE=Release -DOPENCAL_ENABLE_CUDA=ON -DOPENCAL_ENABLE_MPI=OFF `
  -DCMAKE_CUDA_ARCHITECTURES=75
```

编译器路径必须用正斜杠，反斜杠会被 CMake 当成转义写进 `CMakeCCompiler.cmake` 而配置失败。

MPI + CUDA 构建（首次配置一次，`INCLUDE`/`LIB` 要额外加 MS-MPI）：

```powershell
$mpiSdk = "C:\Program Files (x86)\Microsoft SDKs\MPI"
$env:INCLUDE = "$env:INCLUDE;$mpiSdk\Include"
$env:LIB = "$env:LIB;$mpiSdk\Lib\x64"
$env:PATH = "C:\Program Files\Microsoft MPI\Bin;$env:PATH"
cmake -S . -B build_mpi_cuda -G Ninja `
  -DCMAKE_MAKE_PROGRAM="C:/PROGRA~1/MIB055~1/18/COMMUN~1/Common7/IDE/COMMON~1/MICROS~1/CMake/Ninja/ninja.exe" `
  -DCMAKE_C_COMPILER="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" `
  -DCMAKE_CXX_COMPILER="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" `
  -DCMAKE_BUILD_TYPE=Release -DOPENCAL_ENABLE_CUDA=ON -DOPENCAL_ENABLE_MPI=ON `
  -DCMAKE_CUDA_ARCHITECTURES=75
mpiexec -n 2 build_mpi_cuda\bin\opencal_examples.exe --config examples/flow/channel_2d_re5.yaml --output-dir out\run
```

多 rank 验收统一用 `python tools/verify.py --list` 里 tier A 的 `channel_couette` 口径（配置 `examples/flow/channel_2d_re5.yaml`，判据 `linearity_rel_err` 与 `slope_rel_err`）：

```powershell
python tools/verify.py --case channel_couette --build-dir build_mpi_cuda
```

GPU 与域分解的关系（不要退回旧的每节点多卡模型）：

- **一个 rank 只算一张卡**。域分解只有 MPI 那一套（BlockMap / BlockDomain / IndexLists / halo 拓扑），GPU 只是这个块的计算设备；没有「每节点多卡」的配置项，要多用几张卡就多开 rank。
- **一个 rank 可以持有多块**：块的存储、分类、边界、halo、输出都按块进行，rank 只是块的宿主。同 rank 相邻块之间的 ghost 层在内存里直接拷贝（`MpiBlockInfo::local_halos`），不走 MPI。观测器同样按块采样：配置里的坐标是全局格点，逐块命中后各自累加，跨 rank 的归约只做一次；逐 rank 的字段文件按块拆分（文件名带块号）。
- **CUDA 后端要求同 rank 的块尺寸一致**：采集偏移是 rank 级常量表，尺寸不同的块会拿到错误偏移，装配期直接拒绝；宿主后端没有这个限制。
- **设备选择是 `rank % device_count`**，rank 数多于卡数时复用（正确但互相争用）。
- **MPI 交换走设备**：`Execution.Backend=Cuda` 时 halo 由 `GpuHaloPackStrategy` 打包/解包（读设备上的分布函数），宿主缓冲只做传输载体，`Execution.Communication.PdfMode` 只能是 `FullPdf`。
- 单机多 rank 都落在 device 0（`CMAKE_CUDA_ARCHITECTURES=75`），多卡真机与 GPU-aware MPI 都还没做。

验证多 rank 是否一致：同一算例在 `-n 1` 与 `-n 2`（`Blocks=[2,1,1]`）下各跑一次，比较 `FieldSnapshot` 的内区（去掉 halo 重叠层）应逐位相同。`-n 1` 时 MPI 未启用（`MpiEnvironment` 的 `enabled_ = size > 1` 为假），`compile_case` 置 `use_mpi = false` 后跳过分解分支，继续后续装配，配置里的 `Blocks` 不会被读取；因此 `-n 1` 的对照口径是「全局单块」，不能写成 `Blocks=[1,1,1]`。`-n 2` 未在配置中写 `Blocks` 时按 `{size,1,1}` 分解，等价于 `Blocks=[2,1,1]`。块数多于 rank 数时同样适用：`Blocks=[2,2,2]` 在 `-n 2`（每 rank 4 块）与 `-n 8`（每 rank 1 块）下也必须逐位相同，且 PVTI 的 piece 数等于各 rank 块数之和。
