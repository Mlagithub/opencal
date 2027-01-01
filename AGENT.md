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

## 稳定性掩码

- 稳定性掩码（密度 ≤ 0、NaN、Mach 上限）是正确性设施，默认且始终开启，CPU 与 GPU 必须共用 `core/stability_mask.hpp` 中的同一实现并保持位定义一致；它不能作为性能开关被关闭。
- `OPENCAL_ENABLE_HOT_SAFETY_GUARDS` 只控制诊断日志输出（在掩码非零的冷分支记录），不得用来切掉掩码计算。

## C++ 几何、命名与自由函数约定

以下约定适用于新增或修改的 C++ 代码，旧文件随触达逐步收敛，不做全仓一次性重排。

### 1. 坐标与几何

- 坐标使用单一的整数格点值类型（`LatticeIndex`），不按 Global、Local、Halo 等空间派生 `*Coord` 结构；空间由几何对象的接收者与方法名表达。
- 内部盒统一使用半开区间 `[lo, hi)`，所有轴约定 x 变化最快、z 变化最慢；2D 的 `Nz` 归一化由全局几何统一处理，下游不得各自判断 `Nz == 0`。
- 全局扁平等价换算、周期回绕、局部内存↔全局映射、内区判定必须由 `domain` 层几何/拓扑对象统一提供，禁止在求解、观察器、预处理或边界模块重新手写一套。
- 设备端只传 POD 的块变换参数（origin/halo/extents/periodic mask）；不把容器、异常、`std::optional` 或虚接口带入内核参数。
- PDF 流式的链路闭合语义只由块级 `domain::LinkTable` 与 `resolve_link()` 生成并决定；宿主流式与设备流式核都只查表，不得在核内重新判断标志位或重算坐标回绕。

### 2. 方向、标识与单位

- 面方向/偏移使用 `FaceDirection`（轴加正负号）；离散速度使用 lattice 方向索引加表查询。不要在新增或修改的接口里用三个裸 `int`（`dx/dy/dz`）传递方向或偏移。
- 块身份、节点扁平存储下标、三维坐标是不同概念：新接口中块身份使用独立标识类型（如 `BlockId`），扁平下标保留 `core::Index`，坐标分量只放在 `LatticeIndex::x/y/z`。禁止把块号与节点下标都声明成同一 `index_t` 混传。
- 所有尺寸/坐标的乘积、偏移与范围换算在边界输入处检查溢出与上下界；禁止依赖无检查的 `a * b * c` 推导存储尺寸。
- 协议常量必须命名或由配置/能力查询给出；禁止裸常量编码（例如消息 tag 的进制与基数）。

### 3. 自由函数与职责归属

- 有领域不变量或依赖上下文的操作属于对象本身：校验放入构造/工厂，几何查询属于几何对象，投影/切分的共享上下文由算法对象持有。禁止把“调用方必须记得调用的校验”做成游离自由函数。
- 自由函数仅保留：纯数学/设备 kernel、无状态的工厂（`make_*`）、常量、`to_string`、以及匿名命名空间中的测试辅助。
- 若一个自由函数的第一个参数是某个领域对象并查询/改变其状态，应优先迁移为该对象的成员方法。
- 多返回值使用单一中性值类型或结果对象，不使用多个非 const 引用出参。
- 构造期校验失败抛 `ConfigValidationFailed` 或明确的参数异常；跨 rank 的校验必须在进入集合通信/异步导出队列之前完成，并保证所有 rank 对称失败。
- 边界约束的字段校验按 zone 在块循环之前、所有 rank 上执行一次（例如定压出口必须给正密度目标，0 或负值按配置错误处理，不做静默回退）；投影函数只消费已校验的约束，不再重复判断字段合法性。
- 自由函数迁移期间可保留薄适配包装，调用点全部迁移后删除，避免两套实现长期共存。

### 4. 命名与静态检查

- 新/修改接口禁止 `bd/bi/gx/gy/gz/fx/fy/fz/wx/wy/wz/dx/dy/dz/lo/hi/msg/rev/src/dst` 这类缩写；使用完整词（如 `block_domain`、`local_block_index`、`global_x`）。`i/j/k` 仅允许用于不超过约 10 行的循环或数学片段。`core::LatticeBox` 的固定字段名 `lo`/`hi` 以及成员访问（如 `box.lo`、`box.hi`）属于半开盒词汇本身，不在禁用范围；新局部变量仍应使用 `lower`/`upper` 等完整词。
- 仓库根目录维护 `.clang-format` 与 `.clang-tidy` 基线；检查只针对本次变更文件，不要求重排未触达代码：
  - 格式工具固定为 clang-format 22.1.3（`python -m pip install clang-format==22.1.3`）；本地与 CI 版本不一致时 `tools/check_changed_style.py` 直接失败，升级版本需单独提交并做一次全仓重排；
  - `contrib/`、`build/`、`build-*/` 由 `.clang-format-ignore` 排除，不在格式化范围内；
  - include 分组顺序固定为：与源文件同名的头文件排最前（先验证头文件自包含）→ 项目头（`OpenCAL/`）→ 第一方支撑库（`assertor/`、`compi/`、`configweave/`、`logstream/`、`paramweave/`、`serializer/`、`stlcompat/`）→ 第三方库（`gtest/`、`yaml-cpp/`、`metis.h`）→ CUDA SDK → MPI/OpenMP → C 系统与平台头 → C++ 标准库 → 其他；组间空一行、组内按字典序，`#if` 条件块内的包含不跨条件边界移动；
  - 新文件用 `clang-format --dry-run --Werror <file>`；
  - 已跟踪修改文件用 `git clang-format --diff <base> -- <files>` 只检查改动行；
  - 统一入口：`py -3 tools/check_changed_style.py`（可选 `--tidy`、`--base`；依赖 `build/cpu-release/compile_commands.json`，行过滤覆盖改动源文件与相关头文件，检查禁用缩写并把告警视为失败；缺失工具或格式工具版本不符默认失败，仅本地可显式 `--allow-missing-tools` / `--allow-version-mismatch`；内容恰好等于基线版本格式化结果的文件视为纯格式提交，跳过缩写与 tidy 检查）；
  - 层次与接口门禁：`py -3 tools/check_layer_dependencies.py`，同时作为 ctest 用例 `GeometryLayerDependencies` 运行。门禁当前为零历史异常（`LEGACY_EXCEPTIONS` 为空）；不得新增跨层 `#include` 或向白名单添加条目，表示专用适配器放在 `pipeline`，`communication`/`observers` 只依赖低层接口。
- 文本文件换行与空白由根目录 `.gitattributes`（文本统一 LF，Windows 脚本 CRLF）与 `.editorconfig`（非 C++ 文件的缩进与尾随空白）约束。
- 注释遵守本文件“注释规范”：解释约束原因、自包含，不写阶段编号或文档引用。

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
- 文件名同时决定运行时的算例名与输出目录名，改名必须同步已有基线目录与文档中的复现命令。

## tools 目录

只保留可复用的脚本与数据，一次性分析、出图与指标采集脚本不进入仓库。

- `tools/verify.py` + `tools/verification/`：验证门禁清单与运行器（CI 与本地都用它）。
- `tools/check_config_paths.py`、`tools/check_representation_branches.py`：分别约束算例配置路径与表示分支，作为 ctest 用例 `ConfigPathGate`、`RepresentationBranchGate` 运行。
- `tools/check_test_quality.py`：测试目录质量门禁（目录/命名、静态断言伪装用例、固定临时路径、转发头、Whitebox 访问定义等），同时作为 ctest 用例 `TestQualityGate` 运行。
- `tools/ctest_by_label.py`：按 `unit`/`simulation`/`mpi`/`gpu` 标签分组运行 ctest 并打印各组的 pass/fail/skip 计数，skip 超过阈值（默认 5）返回非零。
- `tools/refactor_baseline.py` + `tools/baseline_hashes.json`、`tools/baseline_reference.xz`：多 rank 逐位一致的重构安全网基准。
- `tools/geometry_bench.cpp` + `tools/run_geometry_bench.py`：几何微基准（目标 `opencal_geometry_bench`）。
- `tools/compare_outputs.py`：比较两次运行的输出目录，CSV 按列比数值、其余文件比 SHA-256，用于回归与多 rank 对拍。
- `tools/csv_viewer/`：本地打开的 CSV 浏览器（ECharts + PapaParse）。

## I/O 失败语义与收尾顺序

产物按类别决定写失败后的后果：`SnapshotPiece`、`SnapshotManifest`、`RunManifest`、`AveragedField`、`SpectrumAppend` 为 Fatal，写失败让运行失败；`Checkpoint` 为 NonFatal，失败记一条 ERROR 并作废该份产物，运行继续。绑定执行器时失败统一由 `drain()` 上报，未绑定执行器的立即模式在 `publish` 内处理（Fatal 抛出、NonFatal 记 ERROR）。失败记录带产物类别、步号与首个路径。

收尾顺序固定为：观察器 finalize → drain → cleanup（断点保留策略清理）→ 显式 MPI barrier → MPI_Finalize（由 `MpiEnvironment` 析构触发）。显式 barrier 让所有 rank 都完成收尾与集合通信后才进入退出，即使本次收尾已失败也必须到达。跨 rank 的产物完整性只保证在所有 rank 的 drain 之后，后处理仍需结合退出码判断。

## 构建环境

构建统一使用 Ninja；默认验证基线是 `Release` + double 精度，另有 Debug 与 float 诊断预设（见下）。路径按本机实际安装写死，不依赖 vcvars。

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
| METIS | `contrib/metis`（v5.2.1）与 `contrib/gklib` 子模块。`OPENCAL_USE_METIS` 选项自身默认 ON，首次配置前必须 `git submodule update --init contrib/gklib contrib/metis` |

已有构建目录（都在 `build/` 下）：`build/cpu-release`（CPU + MPI + METIS，Release，含 `opencal_examples` 与测试目标 `opencal_tests_unit` / `opencal_tests_simulation` / `opencal_tests_mpi`，跑 ctest 与 `tools/verify.py` 门禁）、`build/cuda-release`（CUDA + MPI + METIS，Release，arch 75）、`build/cpu-asan`、`build/cpu-release-f32`。`build/CMakeCache.txt`、`build/bin/`、`build/lib/` 等是更早一次 in-source 配置的残留，产物可能过期，不得作为验证基线，也不得据此把 `build/` 当成可清理目录。

五条硬约束：

- **默认且只能增量构建**。CPU 构建编译 186 个 C++ 翻译单元（83 个库源文件、102 个测试源、1 个示例），另有 4 个 `gpu/` 测试与 2 个 `benchmarks/` 源只在 CUDA 构建或显式构建基准目标时编译；CUDA 单元 9 个，核心头文件被 90 多个翻译单元包含，全新编译是十分钟级的墙钟成本，必须避免。禁止 `cmake --build ... --clean-first`、`ninja -t clean`、删除 `build/<preset 名>` 或 `build/`、对已配置目录反复执行 `cmake --preset`；只编改动涉及的目标，不默认把全部测试目标与 `opencal_examples` 一起编。只有 `CMakeLists.txt`/`CMakePresets.json` 或工具链变更、增删源文件、以及下面 `/showIncludes` 前缀损坏这三种情况才允许重新配置，重新配置时只针对受影响的构建目录并说明原因。
- **CUDA 构建必须用 cl 19.44**。CUDA 12.5 只认到 19.44，用 VS18 的 19.51 会让 `cudafe++` 以 0xC0000005 崩溃；同时 `INCLUDE` 必须指向同一套 14.44 的 STL，混入 14.51 的头会触发 `STL1001: expected MSVC Compiler 19.50 or newer`。CMakeLists 在 `OPENCAL_ENABLE_CUDA=ON` 且 `MSVC_VERSION >= 1950` 时会先探测 nvcc 版本并直接 `FATAL_ERROR`，提示改用本节的 VS2022 工具集或 CUDA 13，避免只剩一句 ACCESS_VIOLATION。
- **MS-MPI 的 SDK 不在 Windows SDK 里**。`find_package(MPI)` 只有在 `INCLUDE` 含 `Microsoft SDKs\MPI\Include`、`LIB` 含 `...\Lib\x64` 时才成功，否则报 `MPI_C_WORKS` 缺失而配置失败。
- **配置阶段 `PATH` 必须有 `rc.exe` / `mt.exe` 所在目录**，否则编译器检查会在生成清单资源时失败。
- **增量构建依赖 `/showIncludes` 前缀匹配**。Ninja 用 `msvc_deps_prefix` 匹配 cl 输出的包含提示记录头文件依赖；中文环境下 CMake 3.26 可能把前缀探测成 `??: ????:  ` 这类丢失形式，导致所有目标依赖数为 0、改头文件不触发重编。`CMakeLists.txt` 配置阶段会拒绝空或含 `?` 的前缀；遇到时删除 `build/<预设>/CMakeFiles/<CMake 版本>/` 下的 `CMakeCCompiler.cmake` 与 `CMakeCXXCompiler.cmake`，在 `chcp 65001` 的终端里重新执行 `cmake --preset <预设>`。配置后用 `ninja -C build/cpu-release -t deps` 抽查：项目/contrib 头文件的依赖数应大于 0（MSVC 安装目录下的 STL 头因路径含空格不被记录，属预期）。

CPU 构建（首次或 `CMakeLists.txt` / `CMakePresets.json` 变更后才配置；之后的迭代只增量构建需要的目标）：

```powershell
cmake --preset cpu-release                                      # 仅首次或配置变更后
cmake --build --preset cpu-release --target opencal_tests_unit  # 增量，按目录选 _unit/_simulation/_mpi
ctest --test-dir build/cpu-release -R <用例名或文件模式> --output-on-failure
```

快速语法检查只编单个对象，不链接、不编其余翻译单元（目标名由 `ninja -C build/cpu-release -t targets` 查得）：

```powershell
ninja -C build/cpu-release CMakeFiles/OpenCAL++.dir/src/<路径>.cpp.obj
ninja -C build/cpu-release tests/CMakeFiles/opencal_tests_unit.dir/unit/<路径>.cpp.obj
```

增量构建的取舍：

- 按改动选目标：测试目录按 `tests/unit`、`tests/integration`、`tests/gpu`（仅 CUDA 构建）、`tests/mpi` 拆成 `opencal_tests_unit` / `opencal_tests_simulation` / `opencal_tests_gpu` / `opencal_tests_mpi`，只编对应目标；`tests/benchmarks` 的 `opencal_benchmarks` 默认不编；只改示例只编 `opencal_examples`，改库源码先编 `OpenCAL++` 通过后再编需要的可执行文件。
- `build/cuda-release` 只在改动涉及 `.cu`、`src/backend/` 设备头或 CUDA 专用宿主代码时才编；纯 CPU 迭代不碰它。
- `tools/verify.py` 不触发编译，只运行现有 `opencal_examples` 并比对物理判据。它的 `--build-dir` 默认值是 `build`，在本机会落到 `build/` 的 in-source 残留并在找不到首选路径时递归误选可执行文件，本地运行必须显式写 `py -3 tools/verify.py --build-dir build/cpu-release --cuda-build-dir build/cuda-release`。清单有 40 个门禁（10 个 A 层、30 个 B 层），单条超时 5–40 分钟，只在改动涉及求解内核、边界、分解/MPI、GPU 或观察器指标时用 `--case` 或 `--tier A` 选跑，全量留到交付前。
- 全量 `ctest` 留到交付前跑一次；迭代中用 `-R` 只跑改动相关用例。
- 公共头（`core/`、`domain/` 等被大量翻译单元包含的头）改一处就会触发接近全量重编；要改公共头时先把改动攒齐再编译，不要改一处编一次。

预设（推荐，`CMakePresets.json` 已内置下列环境变量，不必手工设置 `INCLUDE`/`LIB`/`PATH`）：

```powershell
cmake --preset cpu-release          # CPU + MPI + METIS（cl 19.51）→ build/cpu-release
cmake --preset cpu-release-serial   # CPU 无 MPI + METIS → build/cpu-release-serial
cmake --preset cpu-asan             # CPU + MPI + Sanitizers → build/cpu-asan
cmake --preset cpu-release-f32      # CPU + MPI + float 精度 → build/cpu-release-f32
cmake --preset cpu-debug            # CPU + MPI Debug → build/cpu-debug
cmake --preset cuda-release         # CUDA + MPI + METIS（cl 19.44 + nvcc 12.5，sm_75）→ build/cuda-release
cmake --preset cuda-debug           # 同上，Debug → build/cuda-debug
cmake --preset cuda-release-f32     # 同上，float 精度 → build/cuda-release-f32
cmake --build --preset cuda-release
ctest --preset cuda-release
```

消毒器预设 `cpu-asan` 仅用于 CPU 构建：MSVC 使用 `/fsanitize=address`（当前工具链不提供 UBSan），GCC/Clang 使用 `-fsanitize=address,undefined`；不能与 `OPENCAL_ENABLE_CUDA=ON` 同时开启。ASan 运行时 DLL 位于 MSVC 的 `bin/Hostx64/x64` 目录，预设的 `PATH` 已包含该目录。

预设的构建目录是 `build/<preset 名>`，嵌在 `build/` 内；`build/CMakeCache.txt` 等文件是更早的 in-source 配置残留，与预设目录共用 `build/` 这一层。删除 `build/` 或其中的 `bin/`、`lib/` 会连带破坏所有预设构建目录与增量状态。

CUDA 构建：现有 `build/cuda-release` 由 `cuda-release` 预设生成（CUDA + MPI + METIS 均开启），首次配置执行 `cmake --preset cuda-release`，之后 `cmake --build --preset cuda-release`。不使用预设时手工配置必须换一个新的构建目录，不要指向预设目录：

```powershell
$msvc = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207"
$sdk  = "C:\Program Files (x86)\Windows Kits\10"; $v = "10.0.26100.0"
$mpiSdk = "C:\Program Files (x86)\Microsoft SDKs\MPI"
$env:INCLUDE = "$msvc\include;$sdk\Include\$v\ucrt;$sdk\Include\$v\um;$sdk\Include\$v\shared;$sdk\Include\$v\winrt;$mpiSdk\Include"
$env:LIB = "$msvc\lib\x64;$sdk\Lib\$v\ucrt\x64;$sdk\Lib\$v\um\x64;$mpiSdk\Lib\x64"
$env:PATH = "$msvc\bin\Hostx64\x64;$sdk\bin\$v\x64;C:\Program Files\Microsoft MPI\Bin;$env:PATH"
cmake -S . -B build/cuda-release-manual -G Ninja `
  -DCMAKE_MAKE_PROGRAM="C:/Program Files/Microsoft Visual Studio/18/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe" `
  -DCMAKE_C_COMPILER="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" `
  -DCMAKE_CXX_COMPILER="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" `
  -DCMAKE_BUILD_TYPE=Release -DOPENCAL_ENABLE_CUDA=ON -DOPENCAL_ENABLE_MPI=ON `
  -DOPENCAL_USE_METIS=ON -DCMAKE_CUDA_ARCHITECTURES=75
```

编译器路径必须用正斜杠，反斜杠会被 CMake 当成转义写进 `CMakeCCompiler.cmake` 而配置失败。

CUDA 多 rank 运行（`build/cuda-release` 已启用 MPI）：

```powershell
mpiexec -n 2 build\cuda-release\bin\opencal_examples.exe --config case.yaml --output-dir out\run
```

GPU 与域分解的关系：

- **一个 rank 只算一张卡**。域分解只有 MPI 那一套（BlockMap / BlockDomain / IndexLists / halo 拓扑），GPU 只是这个块的计算设备；没有「每节点多卡」的配置项，要多用几张卡就多开 rank。
- **一个 rank 可以持有多块**：块的存储、分类、边界、halo、输出都按块进行，rank 只是块的宿主。同 rank 相邻块之间的 ghost 层在内存里直接拷贝（`MpiBlockInfo::local_halos`），不走 MPI。观测器同样按块采样：配置里的坐标是全局格点，逐块命中后各自累加，跨 rank 的归约只做一次；逐 rank 的字段文件按块拆分（文件名带块号）。
- **同 rank 可以持有不同尺寸的块**：设备内核按块接收各自的 `BlockTransform`（原点、halo、局部/全局尺寸与周期掩码）作为值参数，邻居偏移由该块几何在核内推导；不存在 rank 级偏移表或尺寸一致限制，宿主与 CUDA 后端一致支持混合尺寸块。
- **设备选择是 `rank % device_count`**，rank 数多于卡数时复用（正确但互相争用）。
- **MPI 交换走设备**：`Execution.Backend=Cuda` 时 halo 由 `GpuHaloPackStrategy` 打包/解包（读设备上的分布函数），宿主缓冲只做传输载体，`Execution.Communication.PdfMode` 只能是 `FullPdf`。
- **PDF 分布只有单缓冲**：CPU 与 GPU 都是 `Q×N` 单份存储，AA 槽位 `pdf_slot(q,parity)` 按奇偶交换。GPU 每步先由原位流式核把流式值搬进 next-parity 槽位（内点边 → 内点碰撞 → 边界 → 其余边 → 外点碰撞，与宿主同序），碰撞核只读本节点 next-parity 槽位并写回；没有 ping-pong 第二缓冲。`GpuStreamingSweep` 与 `GpuCollisionSweep` 注册在同一阶段，流式扫部必须排在碰撞扫部之前。
- 单机多 rank 都落在 device 0（`CMAKE_CUDA_ARCHITECTURES=75`），多卡真机尚未验证。GPU-aware MPI 由 `OPENCAL_GPU_AWARE_MPI=ON` 显式开启（默认 OFF，仅对 CUDA-aware 的 MPI 运行时有效），设备指针直传路径只在回环传输测试中验证过，没有在真实 GPU-aware MPI 环境运行。

验证多 rank 是否一致：同一算例 `-n 1`（`Blocks=[1,1,1]`）与 `-n 2`（`Blocks=[2,1,1]`）各跑一次，比较 `FieldSnapshot` 的内区（去掉 halo 重叠层）应逐位相同。块数多于 rank 数时同样适用：`Blocks=[2,2,2]` 在 `-n 2`（每 rank 4 块）与 `-n 8`（每 rank 1 块）下也必须逐位相同，且 PVTI 的 piece 数等于各 rank 块数之和。
