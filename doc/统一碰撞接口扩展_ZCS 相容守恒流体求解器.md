# 统一碰撞接口扩展 — 评审结论与实施方案

## 决策记录

| 决策 | 选择 | 理由 |
|------|------|------|
| EquilibriumFunc 分层 | **ZcsBgkCollision 独立叶节点**，不参数化 BgkCollision | 保持 BgkCollision 单模板参数，ZCS 可与 MRT/TRT 组合 |
| ExtraDataView 热路径优化 | **方案 A**：预取为 `const real_t*` 指针 | 零间接调用，编译器可向量化 |
| velocity_override 移除 | **方案 A - MacroCompute trait**：碰撞算子可选实现 `compute_and_write_macro` 静态方法，kernel 通过 `has_custom_macro_compute_v` trait + `if constexpr` 分发 | 宏观量计算职责归碰撞算子，kernel 不再硬编码 Navier-Stokes 半力修正 |

### 设计修正：CollisionOp 签名从 7 参数扩展为 8 参数

原方案 §Step 1a 提出 `operator()(f_in, rho, u, force, d_params, f_out, idx)` — 7 参数。

**问题**：ZCS 平衡态需要从 ExtraDataView 读取 `m^(φC)` 和 `∇ρ`，但 7 参数签名不包含 `extra`。原方案 §2c 的 `ZcsEquilibrium::compute()` 签名中却有 `const ExtraDataView* extra` 参数——与原 CollisionOp 签名矛盾。

**修正**：CollisionOp 统一签名扩展为 **8 参数**：

```cpp
void operator()(const real_t f_in[], real_t rho, const real_t u[],
                const real_t force[], const void* d_params,
                real_t f_out[], core::Index idx,
                const ExtraDataView* extra) const;
//              ^^^^^^^^^^^^^^^^^^^^^^^^ 新增 — 可为 nullptr
```

标准流体碰撞算子将 `extra` 标记为 `[[maybe_unused]]`，编译器消除开销。

---

## 1. 总体评审结论

**架构方向正确，但需 3 处关键修正。** 修正后评级可从 B+ 提升至 A。

### 核心亮点（保留）

1. **"基元即标量"存储理念**：矢量/张量降解为 ScalarView 组合，IO/checkpoint/GPU 传输自动继承
2. **非侵入式数据总线**：ExtraDataView 仅持有非拥有指针，现有标准流体代码零破坏
3. **PhaseFieldDynamics 退役**：消除 ~100 行重复的 gather/collapse 逻辑

### 致命风险 & 修正方案（已批准）

| # | 风险 | 修正 | 状态 |
|---|------|------|------|
| R1 | ExtraDataView 热路径间接访存 | 预取为 `const real_t*` 指针数组 | ✅ 已批准 |
| R2 | velocity_override 破坏 Allen-Cahn 半力修正 | 宏观量计算移入 CollisionOp 内部 | 🔵 待细化 |
| R3 | EquilibriumFunc 参数污染 BgkCollision | ZcsBgkCollision 为独立叶节点 | ✅ 已批准 |

---

## 2. 已批准方案 #1：ExtraDataView 热路径去虚拟化（对抗 R1）

### 核心思路

在碰撞的**调用侧**（`gather_then_collapse` 或 `ComposedDynamics::collide_and_stream_batch`），将 `ExtraDataView` 的句柄解析为直接的 `const real_t*` / `real_t*` 指针，然后将裸指针传入碰撞算子。碰撞算子内部零间接访问。

### ExtraDataView 设计（修订版）

```cpp
// include/OpenCAL/dynamics/extra_data_view.hpp

namespace opencal::dynamics {

struct ExtraDataView {
    static constexpr int MAX_SCALARS = 32;
    static constexpr int MAX_VECTORS = 8;
    static constexpr int MAX_MACROS  = 4;

    // =========================================================================
    // 注册阶段（setup，CPU only）—— 字符串 → 编译期常量句柄
    // =========================================================================

    /// 注册只读标量通道，返回句柄（setup 阶段、不在热路径）
    int reg_scalar_in(const std::string& name, const ScalarView* view);

    /// 注册读写标量通道
    int reg_scalar_out(const std::string& name, ScalarView* view);

    /// 注册只读矢量通道（D 个连续 ScalarView），返回基句柄
    int reg_vector_in(const std::string& name, const ScalarView* comps[D]);

    /// 注册跨分布宏场引用
    int reg_macro(const std::string& name, const MacroView* view);

    // =========================================================================
    // 热路径接口（内联、直接指针访问，零间接调用）
    // =========================================================================

    /// 返回第 handle 个只读标量的底层 real_t* 指针
    OPENCAL_HOST_DEVICE inline const real_t* scalar_in_ptr(int handle) const {
        return scalars_in_ptr_[handle];
    }

    /// 返回第 handle 个读写标量的底层 real_t* 指针
    OPENCAL_HOST_DEVICE inline real_t* scalar_out_ptr(int handle) const {
        return scalars_out_ptr_[handle];
    }

    /// 返回第 handle 个宏场的速度分量指针
    OPENCAL_HOST_DEVICE inline const real_t* macro_ux_ptr(int handle) const {
        return macros_ux_[handle];
    }
    OPENCAL_HOST_DEVICE inline const real_t* macro_rho_ptr(int handle) const {
        return macros_rho_[handle];
    }
    // ... uy, uz 同理

    // =========================================================================
    // 调试辅助（仅 assert 模式，不在热路径）
    // =========================================================================
#ifdef OPENCAL_DEBUG
    const std::string& handle_name(int handle) const;
    int handle_count() const;
#endif

private:
    // 热路径数据 — 平坦指针数组（通过 ScalarView::data_ptr() 初始化）
    const real_t* scalars_in_ptr_[MAX_SCALARS];
    real_t*       scalars_out_ptr_[MAX_SCALARS];
    const real_t* macros_rho_[MAX_MACROS];
    const real_t* macros_ux_[MAX_MACROS];
    const real_t* macros_uy_[MAX_MACROS];
    const real_t* macros_uz_[MAX_MACROS];

    int num_scalars_ = 0, num_vectors_ = 0, num_macros_ = 0;

    // 注册映射（不在热路径，不在 GPU 端）
    std::unordered_map<std::string, int> name_to_handle_;
};
```

### 热路径调用模式

```cpp
// 在 collide_and_stream_batch 中，循环外预取指针：
void collide_and_stream_batch(span<const Index> indices, int parity) override {
    // —— 预取 ExtraData 指针（循环外，一次性） ——
    // 注：handle 值来自 extra_handles 编译期常量（§4.5），无运行时开销
    const real_t* __restrict m_phi_c_x = nullptr;
    const real_t* __restrict m_phi_c_y = nullptr;
    const real_t* __restrict grad_rho_x = nullptr;
    const real_t* __restrict grad_rho_y = nullptr;
    real_t* __restrict phi_out = nullptr;
    const real_t* __restrict adv_ux = nullptr;    // advection velocity from peer distribution
    const real_t* __restrict adv_uy = nullptr;

    if (extra_data_) {
        m_phi_c_x  = extra_data_->scalar_in_ptr(H_M_PHI_C_0);
        m_phi_c_y  = extra_data_->scalar_in_ptr(H_M_PHI_C_1);
        grad_rho_x = extra_data_->scalar_in_ptr(H_GRAD_RHO_0);
        grad_rho_y = extra_data_->scalar_in_ptr(H_GRAD_RHO_1);
        phi_out    = extra_data_->scalar_out_ptr(H_ORDER_PARAM);
        adv_ux     = extra_data_->macro_ux_ptr(advection_macro_handle_);  // runtime handle
        adv_uy     = extra_data_->macro_uy_ptr(advection_macro_handle_);
    }

    // —— 热循环 ——
    for (Index idx : indices) {
        // gather ...
        // 碰撞算子接收预取指针，直接索引：
        //   real_t mcx = m_phi_c_x[idx];   ← 单次 global load，可合并
    }
}
```

### GPU 端 DeviceExtraData（修订版）

```cpp
struct DeviceExtraData {
    const real_t* __restrict scalars_in[MAX_SCALARS];
    real_t* __restrict       scalars_out[MAX_SCALARS];
    const real_t* __restrict macros_rho[MAX_MACROS];
    const real_t* __restrict macros_ux[MAX_MACROS];
    const real_t* __restrict macros_uy[MAX_MACROS];
    const real_t* __restrict macros_uz[MAX_MACROS];
    int num_scalars, num_vectors, num_macros;
};
```

`__restrict` 允许编译器通过 GPU 的 LDG（read-only texture cache）加载只读指针，提升 ~15-20% 带宽利用率。

---

## 3. 已批准方案 #3：ZcsBgkCollision 为独立叶节点（对抗 R3）

### 核心思路

`BgkCollision<Lattice>` 保持单模板参数不变。ZCS 的平衡态差异通过**独立叶节点** `ZcsBgkCollision<Lattice>` 表达，而非给 `BgkCollision` 添加 `EquilibriumFunc` 模板参数。

### 类型层级

```
BgkCollision<L>                          ← 标准 BGK（compute_feq）
ZcsBgkCollision<L>                       ← ZCS BGK（compute_zcs_feq），独立叶节点
    ↑
    两者共享相同的静态接口（get_tau / get_omega / get_shear_tau / modify_shear_params）
    因此均可与 AddForce、AddSGS、LiftToMomentSpace 组合
```

### ZcsBgkCollision 实现骨架

```cpp
// include/OpenCAL/dynamics/multiphase/phase_field/zcs_bgk_collision.hpp

template <typename Lattice>
struct ZcsBgkCollision {
    using param_type = backend::DeviceBgkParams;  // 与 BgkCollision 相同

    static constexpr bool has_force       = false;
    static constexpr bool has_sgs         = false;
    static constexpr bool has_multiphase  = false;
    static constexpr bool moment_space    = false;
    static constexpr SgsVariant sgs_variant       = SgsVariant::None;
    static constexpr ForceVariant force_variant   = ForceVariant::None;

    core::real_t omega;

    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        [[maybe_unused]] const core::real_t force[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        core::real_t omega_eff = omega;
        if (d_params != nullptr) {
            omega_eff = static_cast<const param_type*>(d_params)->omega;
        }
        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t feq = ZcsEquilibrium<Lattice>::compute(i, rho, u);
            f_out[i] = f_in[i] - omega_eff * (f_in[i] - feq);
        }
    }

    // ---- 以下接口与 BgkCollision 完全相同（可考虑提取为 mixin） ----
    OPENCAL_HOST_DEV static core::real_t get_tau(const void* d_params) { /* 同上 */ }
    OPENCAL_HOST_DEV static core::real_t get_omega(const void* d_params) { /* 同上 */ }
    OPENCAL_HOST_DEV static core::Vector<core::real_t, Lattice::D> get_body_force(
        const void* d_params) { /* 同上 */ }
    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const void* d_params) { /* 同上 */ }
    OPENCAL_HOST_DEV static void modify_shear_params(
        param_type& p, core::real_t tau_eff) { /* 同上 */ }
    static param_type make_device_params(
        core::real_t omega, const core::Vector<core::real_t, 3>& body_force) { /* 同上 */ }
};
```

### ZCS 模型注册

```cpp
// registered_models.hpp 新增：

template <typename Lattice>
using ZcsBgkGuoComposed = ComposedDynamics<Lattice,
    AddForce<ZcsBgkCollision<Lattice>, ZcsForce<Lattice>, Lattice>>;

// ZCS + MRT（矩空间 ZCS, 未来扩展）
template <typename Lattice>
using ZcsMrtComposed = ComposedDynamics<Lattice,
    AddForce<
        LiftToMomentSpace<ZcsBgkCollision<Lattice>, MrtTransform<Lattice>>,
        ZcsForce<Lattice>, Lattice>>;
```

### 优势总结

- `BgkCollision` 不受影响，所有现有类型别名和注册不变
- `ZcsBgkCollision` 可独立与 `AddForce`/`AddSGS`/`LiftToMomentSpace` 组合
- 矩空间 ZCS 通过 `LiftToMomentSpace<ZcsBgkCollision<L>, MrtTransform<L>>` 自然表达
- 未来新增其他平衡态变体（如 Entropic、KBC）同理

### 3.1 CRTP mixin：BgkParamInterface（消除代码重复）

**动机**：`BgkCollision` 和 `ZcsBgkCollision` 的静态参数接口完全相同（均使用 `DeviceBgkParams`，含 `tau`/`omega`/`body_force` 字段）。提取为 CRTP mixin 避免 ~45 行重复代码。

`RegularizedCollision` 使用不同的 `DeviceRegularizedParams`（仅含 `omega`，无 `tau` 和 `body_force`），故**不纳入此 mixin**。

```cpp
// include/OpenCAL/dynamics/bgk_param_interface.hpp（新文件）

namespace opencal::dynamics {

/// CRTP mixin：提供基于 DeviceBgkParams 的标准参数访问接口。
/// 适用于使用单一松弛时间 + 体积力的碰撞算子（BgkCollision、ZcsBgkCollision）。
///
/// @tparam Derived   CRTP 派生类（必须定义 param_type = DeviceBgkParams）
/// @tparam Lattice   格点类型
template <typename Derived, typename Lattice>
struct BgkParamInterface {
    using param_type = backend::DeviceBgkParams;

    // ── CollisionOp 概念要求的参数访问 ──────────────────────
    OPENCAL_HOST_DEV static core::real_t get_tau(const void* d_params) {
        if (d_params == nullptr) return core::real_t(0.5);
        return static_cast<const param_type*>(d_params)->tau;
    }
    OPENCAL_HOST_DEV static core::real_t get_omega(const void* d_params) {
        if (d_params == nullptr) return core::real_t(2.0);
        return static_cast<const param_type*>(d_params)->omega;
    }
    OPENCAL_HOST_DEV static core::Vector<core::real_t, Lattice::D> get_body_force(
        const void* d_params)
    {
        if (d_params == nullptr) return {};
        auto bf = static_cast<const param_type*>(d_params)->body_force;
        core::Vector<core::real_t, Lattice::D> result{};
        for (int d = 0; d < Lattice::D; ++d) result[d] = bf[d];
        return result;
    }

    // ── ShearAwareCollisionOp 要求的扩展接口 ─────────────────
    // BGK 的剪切松弛时间 = 松弛时间（单松弛）
    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const void* d_params) {
        return get_tau(d_params);
    }
    OPENCAL_HOST_DEV static void modify_shear_params(
        param_type& p, core::real_t tau_eff)
    {
        p.tau   = tau_eff;
        p.omega = core::real_t(1) / tau_eff;
    }

    // ── 设备参数构造 ────────────────────────────────────────
    static param_type make_device_params(
        core::real_t omega, const core::Vector<core::real_t, 3>& body_force)
    {
        return {omega, core::real_t(1) / omega, body_force};
    }
    static param_type make_default_params(core::real_t omega) {
        return {omega, core::real_t(1) / omega, {}};
    }
};

} // namespace opencal::dynamics
```

**集成方式**：

```cpp
// bgk_collision.hpp — 修订后
template <typename Lattice>
struct BgkCollision : BgkParamInterface<BgkCollision<Lattice>, Lattice> {
    // 只保留：能力标志 + omega 成员 + operator()
    // 所有 param_type / get_tau / get_omega / ... 继承自 BgkParamInterface

    static constexpr bool has_force       = false;
    static constexpr bool has_sgs         = false;
    static constexpr bool has_multiphase  = false;
    static constexpr bool moment_space    = false;
    static constexpr SgsVariant sgs_variant       = SgsVariant::None;
    static constexpr ForceVariant force_variant   = ForceVariant::None;

    core::real_t omega;

    OPENCAL_HOST_DEV BgkCollision() : omega(core::real_t(2.0)) {}
    explicit OPENCAL_HOST_DEV BgkCollision(core::real_t omega_) : omega(omega_) {}

    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[], core::real_t rho, const core::real_t u[],
        [[maybe_unused]] const core::real_t force[], const void* d_params,
        core::real_t f_out[], [[maybe_unused]] core::Index idx,
        [[maybe_unused]] const ExtraDataView* extra) const
    {
        core::real_t omega_eff = omega;
        if (d_params != nullptr) {
            omega_eff = static_cast<const param_type*>(d_params)->omega;
        }
        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t feq = compute_feq<Lattice>(i, rho, u);
            f_out[i] = f_in[i] - omega_eff * (f_in[i] - feq);
        }
    }
};

// zcs_bgk_collision.hpp — 同样继承
template <typename Lattice>
struct ZcsBgkCollision : BgkParamInterface<ZcsBgkCollision<Lattice>, Lattice> {
    // 能力标志 + omega 成员 + operator()（使用 ZcsEquilibrium）
    // 参数接口全部继承
    // ...
};
```

---

## 4. 已批准方案 #2：MacroCompute trait — velocity_override 移除（对抗 R2）

### 核心思路

`gather_then_collapse` 不再硬编码 `u_phy = u + force/(2*rho)`（Navier-Stokes 半力修正）。改为通过 trait 检测碰撞算子是否提供自定义宏观量计算方法——如果提供，完全委托；否则走默认流体路径。分支在编译期通过 `if constexpr` 消除。

### 4.1 Trait 定义

```cpp
// collision_concepts.hpp 新增

/// SFINAE trait: 检测 CollisionOp 是否提供自定义宏观量计算（const 实例方法）
template <typename T, typename Lattice, typename = void>
struct has_custom_macro_compute : std::false_type {};

template <typename T, typename Lattice>
struct has_custom_macro_compute<T, Lattice, std::void_t<
    decltype(std::declval<const T&>().compute_and_write_macro(
        std::declval<const core::real_t*>(),            // f_in[Q]
        std::declval<core::Index>(),                     // idx
        std::declval<const ExtraDataView*>(),            // extra
        std::declval<core::real_t&>(),                   // rho (out)
        std::declval<core::real_t*>(),                   // u[D] (out)
        std::declval<domain::MacroView&>(),              // macro
        std::declval<const core::Vector<core::real_t, Lattice::D>&>()  // force
    ))
>> : std::true_type {};

template <typename T, typename Lattice>
inline constexpr bool has_custom_macro_compute_v =
    has_custom_macro_compute<T, Lattice>::value;
```

**为何是 const 实例方法而非静态方法？**

标量分布的宏观量计算需要知道"平流速度来自哪个分布提供的 MacroView"——该信息在 setup 阶段通过 ExtraDataView 注册确定，存储为碰撞算子实例成员 `advection_macro_handle_`。这不是编译期常量（不同模拟中分布索引可能不同），因此需要实例方法访问。

### 4.2 gather_then_collapse 修订（两个重载）

```cpp
// relaxation_kernel.hpp — 两个重载均增加 extra 参数 + if constexpr 分发

template <typename Lattice, typename RelaxOp>
inline void gather_then_collapse(
    domain::PdfView<Lattice>& pdfs,
    domain::MacroView& macro,
    core::Index idx, int parity,
    const RelaxOp& relax_op,
    uint64_t& err_mask,
    const core::Vector<core::real_t, Lattice::D>& force = {},
    const ExtraDataView* extra = nullptr)     // ← 新增
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    const int next_parity = 1 - parity;

    // ═══════════ Phase 1: GATHER (不变) ═══════════
    const core::Index Nx = pdfs.nx(), Ny = pdfs.ny(), Nz = pdfs.nz();
    const bool px = pdfs.per_x(), py = pdfs.per_y(), pz = pdfs.per_z();

    std::array<core::real_t, Q> f_in;
    for (int i = 0; i < Q; ++i) {
        int gather_dir = Lattice::opp[i];
        auto opt_neighbor = domain::BlockDomain::neighbor_static<Lattice>(
            idx, gather_dir, Nx, Ny, Nz, px, py, pz);
        if (opt_neighbor) {
            f_in[i] = pdfs.f(*opt_neighbor, i, parity);
        } else {
            f_in[i] = pdfs.f(idx, Lattice::opp[i], parity);
        }
    }

    // ═══════════ Phase 2: MACRO — 编译期分派 ═══════════
    core::real_t rho;
    core::Vector<core::real_t, D> u;

    if constexpr (has_custom_macro_compute_v<RelaxOp, Lattice>) {
        // ── 自定义路径：碰撞算子完全负责宏观量计算和 MacroView 写入 ──
        core::real_t u_arr[D];
        relax_op.compute_and_write_macro(                     // const 实例方法
            f_in.data(), idx, extra, rho, u_arr, macro, force);
        for (int d = 0; d < D; ++d) u[d] = u_arr[d];
        // 注意：不做隐式半力修正 — compute_and_write_macro 内部决定
    } else {
        // ── 默认路径：标准流体（Navier-Stokes 半力修正） ──
        auto f_acc = [&](int i) { return f_in[i]; };
        rho = compute_rho<Lattice>(f_acc);
        u = compute_velocity<Lattice>(f_acc, rho);
        macro.rho(idx) = rho;
        core::Vector<core::real_t, D> u_phy = u + force / (core::real_t(2) * rho);
        macro.template set_velocity<D>(idx, u_phy);
    }

    // ═══════════ Stability guard (不变) ═══════════
    err_mask |= ASSERT_LBM_STABLE_MASK(rho, u.norm_sq(), Lattice::cs_sq);

    // ═══════════ Phase 3: RELAX (→ relax_op.relax()) ═══════════
    std::array<core::real_t, Q> f_out = relax_op.relax(f_in, rho, u, force);

    // ═══════════ Phase 4: SCATTER (不变) ═══════════
    for (int i = 0; i < Q; ++i) {
        pdfs.f(idx, i, next_parity) = f_out[i];
    }
}

// Fast-path 重载（NeighborOffsets）同理 — 仅 GATHER 不同，MACRO/RELAX/SCATTER 相同
```

### 4.3 关键设计细节

**为什么是 const 实例方法？**

标量分布的 `compute_and_write_macro` 需要知道"从哪个分布读取平流速度"——这是运行时配置信息（分布 0、分布 1 等的 MacroView 均可提供速度），存储为碰撞算子实例成员 `advection_macro_handle_`。

**为什么 `if constexpr` 分支在 kernel 层而非 CollisionOp 层？**

因为 `gather_then_collapse` 负责"宏观量 → MacroView 写入"的完整流程。移到 CollisionOp 内部会导致每个碰撞算子重复 MacroView 写入代码。

**标准流体零开销**：

```cpp
// BgkCollision 不声明 compute_and_write_macro → trait 为 false
// → if constexpr 分支在编译期消除 → 生成代码与当前完全一致
```

### 4.4 AddSource 实现自定义 MacroCompute（标量源项）

```cpp
// add_source.hpp 新增

template <typename BaseCollision, typename SourceScheme, typename Lattice>
struct AddSource : BaseCollision {
    // ... 现有代码 ...

    // ── 标量源项的 MacroCompute 接口 ──

    /// 存储提供平流速度的对等分布宏场句柄。
    /// 由 init_fields() 或 ExtraDataView 注册阶段设置。
    /// 在纯矢量力模式（非标量源项）下不使用。
    int advection_macro_handle_ = -1;  // -1 = 未设置

    void set_advection_macro_handle(int h) { advection_macro_handle_ = h; }

    /// 标量分布宏观量计算（const 实例方法）：
    ///   rho = Σ f_in = φ（序参数）
    ///   u   = 对等分布宏观速度（从 ExtraDataView 宏场句柄读取）
    ///
    /// 注意：不对 force 做半力修正 — force[] 承载的是化学势梯度 λn，
    ///       不是动量源项。
    template <int D = Lattice::D>
    OPENCAL_HOST_DEVICE void compute_and_write_macro(
        const core::real_t f_in[],
        core::Index idx,
        const ExtraDataView* extra,
        core::real_t& rho,
        core::real_t u[],
        domain::MacroView& macro,
        const core::Vector<core::real_t, Lattice::D>& /*force*/) const
    {
        // (1) 序参数 φ = Σ g_i
        rho = 0;
        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) rho += f_in[i];

        // (2) 平流速度 = 对等分布宏观速度
        //     从句柄指向的 MacroView 读取，句柄在 setup 阶段由 ExtraDataView 注册
        const int h = advection_macro_handle_;
        if (extra && h >= 0) {
            u[0] = extra->macro_ux_ptr(h) ? extra->macro_ux_ptr(h)[idx]
                   : core::real_t(0);
            if constexpr (D >= 2) {
                u[1] = extra->macro_uy_ptr(h) ? extra->macro_uy_ptr(h)[idx]
                       : core::real_t(0);
            }
            if constexpr (D >= 3) {
                u[2] = extra->macro_uz_ptr(h) ? extra->macro_uz_ptr(h)[idx]
                       : core::real_t(0);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < D; ++d) u[d] = core::real_t(0);
        }

        // (3) 写入 MacroView — 不做半力修正
        macro.rho(idx) = rho;
        macro.template set_velocity<D>(idx, u);
    }
};
```

**setup 阶段示例**（PhaseField 模型）：

```cpp
// phasefield.hpp: PhaseFieldModel::init_fields()
auto& extra = sim.distributions[1].extra_data;       // 标量分布
extra.reg_vector_in("lambda_n", lambda_n_comps);      // λn → handles 0..D-1
int fluid_macro_handle = extra.reg_macro(             // 流体分布 MacroView → handle N
    "advection_velocity", &sim.distributions[0].macro_view.value());

// 将碰撞算子的平流速度来源句柄设置为流体分布的宏场
auto& collision = sim.distributions[1].dyn_components.composed_dynamics.collision();
collision.set_advection_macro_handle(fluid_macro_handle);
```

此设计使标量分布可配置从**任意对等分布**获取平流速度——不假设"主力分布"的存在。多相框架中所有分布地位平等。

### 4.5 句柄管理约定

**设计原则**：所有分布地位平等，不存在"主流体"。标量分布的平流速度来源通过 `advection_macro_handle_` 实例成员在 setup 阶段配置（§4.4），不依赖硬编码句柄。

**编译期标量/矢量句柄常量**（在 `extra_handles` 命名空间中分配）：

```cpp
// extra_data_handles.hpp
namespace opencal::extra_handles {
    // ── 标量句柄（读写，单一分布内全局常量） ──
    inline constexpr int ORDER_PARAMETER = 0;  // φ

    // ── 矢量句柄（只读，D 分量连续排列） ──
    inline constexpr int LAMBDA_N   = 0;  // λ n（相场 Allen-Cahn, D 分量）
    inline constexpr int M_PHI_C    = 2;  // m^(φC)（ZCS, D 分量）
    inline constexpr int GRAD_RHO   = 4;  // ∇ρ（ZCS, D 分量）

    // ── 宏场句柄 ──
    // 由 reg_macro() 按注册顺序动态分配，不在此预定义
    // 标量分布通过 set_advection_macro_handle() 记录所需宏场句柄
}
```

**宏场句柄生命周期**：

```
ExtraDataView::reg_macro("advection_velocity", &peer_macro_view)
  → 分配下一个可用宏场句柄 (0, 1, 2, ...)
  → 返回该句柄
  → 调用方将其传给 collision.set_advection_macro_handle(handle)
  → 碰撞热路径通过 extra->macro_ux_ptr(handle)[idx] 读取
```

此设计下，宏场句柄是**运行时可控但 setup 后不可变**的整数——不在热路径引入分支，同时给予分布完全的对等灵活性。

### 4.6 交互总结

| 碰撞算子 | compute_and_write_macro | 行为 |
|---------|------------------------|------|
| `BgkCollision<L>` | 未实现（trait=false） | 默认路径：compute_rho + compute_velocity + 半力修正 |
| `RegularizedCollision<L>` | 未实现 | 同上 |
| `LiftToMomentSpace<*, *>` | 未实现 | 同上 |
| `AddForce<Bgk, Guo>` | 未实现 | 同上（力通过 AddForce 内部处理） |
| `AddSGS<Bgk, Smag>` | 未实现 | 同上 |
| `AddSource<Bgk, ChemicalPotential>` | **实现** | 自定义：φ=Σf_in, u=对等分布速度（通过 `advection_macro_handle_`），无半力修正 |
| `ZcsBgkCollision<L>` | 未实现 | 同默认路径（ZCS 的特殊性在平衡态中，不在宏观量计算） |
| `AddForce<ZcsBgk, ZcsForce>` | 未实现 | 同上 |
| `AddSource<ZcsBgk, ChemicalPotential>` | **实现** | 同上标量源项行为 |

**关键**：`compute_and_write_macro` 的实现仅由 `AddSource` + 标量源项提供。所有纯流体碰撞算子走默认路径，零开销。

---

## 5. 实现分期（修订版）

### Phase 1：核心框架改动（不改物理）

| 步骤 | 内容 | 文件 |
|------|------|------|
| 1a | CollisionOp 概念扩展为 **8 参数**：`operator()(f_in, rho, u, force, d_params, f_out, idx, extra)` | `collision_concepts.hpp` |
| 1b | **提取 `BgkParamInterface<Derived, L>` CRTP mixin**（消除 BgkCollision 与 ZcsBgkCollision 的静态参数接口重复，§3.1） | `bgk_param_interface.hpp`（新文件） |
| 1c | `BgkCollision` 改为继承 `BgkParamInterface`，仅保留能力标志 + omega + operator() | `bgk_collision.hpp` |
| 1d | 所有叶节点/组合子 `operator()` 加 `[[maybe_unused]] Index idx` 和 `[[maybe_unused]] const ExtraDataView* extra`（8 参数签名） | `bgk_collision.hpp`, `regularized_collision.hpp`, `add_source.hpp`, `add_sgs.hpp`, `lift_to_moment_space.hpp` |
| 1e | `ComposedDynamics::relax()` 透传 `idx` 和 `extra` | `composed_dynamics.hpp` |
| 1f | `gather_then_collapse` 签名增加 `const ExtraDataView* extra = nullptr`，实现 `has_custom_macro_compute_v` 分派（§4.2） | `relaxation_kernel.hpp` |
| 1g | GPU kernel 增加 `DeviceExtraData*`、`idx` 和 `extra` 透传 | GPU kernel 文件 |
| 1h | **ExtraDataView 实现**（注册 + `scalar_in_ptr()`/`macro_ux_ptr()` 等预取 API） | `extra_data_view.hpp`（新文件） |
| 1i | `DeviceExtraData` 结构体（GPU 端，`__restrict` 指针数组） | GPU 头文件 |
| 1j | 编译期句柄常量定义（`extra_handles` 命名空间，§4.5） | `extra_data_handles.hpp`（新文件） |
| 1k | `has_custom_macro_compute` trait 定义（§4.1） | `collision_concepts.hpp` |
| 1l | `Distribution` 结构体增加 `extra_data_views` 成员 | `simulation_assembly.hpp` |

**验证**：现有腔流/渠道流测试回归通过（`idx=0`、`extra=nullptr`、`has_custom_macro_compute=false` 走默认路径，不改变任何行为）。

### Phase 2：PhaseFieldDynamics 退役

| 步骤 | 内容 | 文件 |
|------|------|------|
| 2a | `ChemicalPotentialSource::apply_source_term` 增加 `idx` 和 `extra` 参数，从 `extra->scalar_in_ptr(H_LAMBDA_N)[idx]` 读取 λn | `chemical_potential_source.hpp` |
| 2b | `AddSource` 声明 `has_custom_macro_compute = true`（当 `is_scalar_source`），实现 `compute_and_write_macro`（§4.4） | `add_source.hpp` |
| 2c | PhaseFieldModel::assemble() 配置 ExtraDataView（fluid_macro → handle 0, lambda_n → handle 0..D-1） | `phasefield.hpp` |
| 2d | 标量分布改为 `ComposedDynamics<D2Q5, AddSource<BgkCollision, ChemicalPotentialSource>>` | `phasefield.hpp` |
| 2e | **删除** `phase_field_dynamics.hpp` | 删除文件 |
| 2f | 更新 `registered_models.hpp`（PhaseFieldScalar 使用 ComposedDynamics） | `registered_models.hpp` |

**验证**：2D 方形液滴变形为圆形，φ 守恒。PhaseFieldDynamics 删除前后结果一致。

### Phase 3：ZCS 相容守恒流体求解器

| 步骤 | 内容 | 文件 |
|------|------|------|
| 3a | `ZcsEquilibrium<Lattice>` 实现（`compute()` 静态方法） | `zcs_equilibrium.hpp`（新文件） |
| 3b | `ZcsBgkCollision<Lattice>` 独立叶节点 | `zcs_bgk_collision.hpp`（新文件） |
| 3c | `ZcsForce<Lattice>` 力方案（含可配置 M_2F 简化） | `zcs_force.hpp`（新文件） |
| 3d | 耦合扫掠扩展：写入 `m^(φC)` 和 `∇ρ` 到流体 ExtraData | `phase_field_coupling.cpp` |
| 3e | 流体分布使用 `ComposedDynamics<D2Q9, AddForce<ZcsBgkCollision, ZcsForce>>` | `phasefield.hpp` |
| 3f | 注册 "ZCS_Guo" 碰撞类型 | `registered_models.hpp` |

**验证**：
- Laplace 定律（Δp = σ/R 线性关系）
- 伽利略不变性（移动液滴保持圆形）
- 1000:1 密度比稳定运行，质量守恒 < 10⁻⁶

### Phase 4：GPU 路径适配

| 步骤 | 内容 |
|------|------|
| 4a | GPU kernel 支持 `DeviceExtraData`（设备指针数组） |
| 4b | `ZcsBgkCollision` 和 `ZcsForce` 标记 `OPENCAL_HOST_DEVICE` |
| 4c | GPU 显式模板实例化（ZCS 组合） |

---

## 6. 待定与开放问题

1. **编译期句柄分配策略**：`extra_handles` 的整数常量应由集中式头文件手动管理，还是通过代码生成脚本从 `DistributionSpec::scalar_fields` 自动生成？前者简单但需手动维护，后者自动化但有依赖。建议先用集中式头文件手动管理（字段量 < 20），未来超过阈值后再考虑代码生成。

2. **ExtraDataView 在 GPU kernel 的传递方式**：`DeviceExtraData` 是按值传入 kernel（寄存器压力）还是通过 constant memory / `__restrict` 全局指针？取决于 MAX_SCALARS × sizeof(real_t*) 的大小。32 × 8 = 256 bytes（标量指针）+ 4 × 4 × 8 = 128 bytes（宏场指针）= 384 bytes — 在寄存器压力可接受范围内。建议 Phase 4 时通过 profiling 确定。

3. **`add_source.hpp` 中 `advection_macro_handle_` 的初始化时机**：由于 `AddSource` 通过组合子模板层数可变的嵌套构造（如 `AddSGS<AddSource<...>>`），`set_advection_macro_handle()` 需要在最内层的 `AddSource` 实例上调用。建议在 `ComposedDynamics` 构造函数中或 ExtraDataView 注册后统一设置，避免遗漏。

---

## 7. 验证清单

- [ ] `idx` 参数和 `extra=nullptr` 不改变现有流体测试结果
- [ ] 2D 方形液滴 2:1 密度比：变形为圆形，φ 守恒
- [ ] 2D 方形液滴 1000:1 密度比（ZCS）：稳定运行
- [ ] Laplace 定律：Δp ∝ 1/R
- [ ] 伽利略不变性：移动液滴与静止液滴演化一致
- [ ] PhaseFieldDynamics 删除前后结果逐 bit 一致
- [ ] GPU 路径运行结果与 CPU 路径一致（容差 1e-10）
- [ ] 性能回归：标准 BGK 流体碰撞吞吐量不低于当前基准
