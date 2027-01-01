// ============================================================================
//  moment_kernels.cu — Moment 表示的设备侧内核与宿主同步外壳
// ============================================================================
//
//  覆盖周期面、任意固体节点与 cut link，以及速度入口、零梯度/对流/定压
//  出口补丁；碰撞支持 BGK 与 CentralMoment，可叠加 Smagorinsky 或 Wale
//  亚格子模型；浮点链路为 FP64。
//
//  内核分段与宿主的 Moment 推进步骤一一对应：
//
//    moment_collide_kernel       节点局部：松弛 Pi，写 pi_post + omega_eff
//    moment_gather_tile_kernel   邻居拉取：shared tile 缓存重建输入，按方向
//                                累加 (rho, rho*u, 二阶矩) 写下一层
//    moment_cut_link_wall_kernel 每个 cut link 重建反弹值，把矩贡献加到目标点，
//                                并把动量交换累计成壁面力
//    非周期面补丁内核           按记录写入口/出口节点，排在壁面之后
//
//  重建所需的平衡态、Pi 的二阶/三阶 Hermite 投影、三阶张量与 Guo 力增量都
//  来自宿主与设备共享的数学原语；本文件只保留内核调度与数据搬运，避免同一
//  公式在两边各写一份后随修改漂移。

#include <OpenCAL/backend/moment_gpu.hpp>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/communication/gpu_halo_stream.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/dynamics/moment_math.hpp>
#include <OpenCAL/dynamics/rules/central_moment_rule.hpp>
#include <OpenCAL/dynamics/rules/cumulant_rule.hpp>
#include <OpenCAL/dynamics/rules/force_rule.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/representation/moment/storage.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::backend
{
    namespace
    {

        using core::Index;
        using core::real_t;

        /// CUDA 调用的统一检查：Moment 设备引擎的缓冲分配、拷贝与内核启动都走
        /// runtime API，所有错误必须带上下文字符串抛出，避免只留下一句失败返回。
        /// 抛 DeviceError 而不是普通运行时错误：调用方据此把运行终态判为
        /// DeviceError（独立退出码），而不是误报成配置输入错误。
        inline void cuda_ok(cudaError_t status, const char *what)
        {
            if (status != cudaSuccess)
                throw DeviceError(std::string("moment gpu: ") + what + ": " +
                                  cudaGetErrorString(status));
        }

        /// 设备上一段连续缓冲：n_comp 行 × stride 个元素（分量主序）。
        class DeviceBuffer
        {
          public:
            DeviceBuffer() = default;
            ~DeviceBuffer()
            {
                if (data_)
                    cudaFree(data_);
            }
            DeviceBuffer(const DeviceBuffer &) = delete;
            DeviceBuffer &operator=(const DeviceBuffer &) = delete;

            void reset(Index stride, int comps)
            {
                if (data_)
                {
                    cudaFree(data_);
                    data_ = nullptr;
                }
                stride_ = stride;
                comps_ = comps;
                const std::size_t bytes = static_cast<std::size_t>(stride) *
                                          static_cast<std::size_t>(comps) * sizeof(real_t);
                if (bytes == 0)
                    return;
                cuda_ok(cudaMalloc(reinterpret_cast<void **>(&data_), bytes), "device buffer");
            }

            real_t *data()
            {
                return data_;
            }
            const real_t *data() const
            {
                return data_;
            }
            Index stride() const
            {
                return stride_;
            }
            int comps() const
            {
                return comps_;
            }

          private:
            real_t *data_ = nullptr;
            Index stride_ = 0;
            int comps_ = 0;
        };

        /// 对称二阶张量的独立分量线性下标，与 MomentLayout::pi_index 同一定义。
        template <int D> __host__ __device__ constexpr int pidx(int a, int b)
        {
            return opencal::representation::moment::MomentLayout<D>::pi_index(a, b);
        }

        /// 设备上一段裸字节缓冲。固体位图、cut link 表、壁面力记录与归约结果都不是
        /// real_t 数组，用这个比 DeviceBuffer 直白。
        class DeviceRaw
        {
          public:
            DeviceRaw() = default;
            ~DeviceRaw()
            {
                if (data_)
                    cudaFree(data_);
            }
            DeviceRaw(const DeviceRaw &) = delete;
            DeviceRaw &operator=(const DeviceRaw &) = delete;

            void reset(std::size_t bytes)
            {
                // 允许重复调用：补丁表在运行中可能被整体替换。
                if (data_)
                {
                    cudaFree(data_);
                    data_ = nullptr;
                    bytes_ = 0;
                }
                if (bytes == 0)
                    return;
                cuda_ok(cudaMalloc(&data_, bytes), "raw device buffer");
                bytes_ = bytes;
            }

            void upload(const void *src, cudaStream_t stream)
            {
                if (bytes_ == 0)
                    return;
                cuda_ok(cudaMemcpyAsync(data_, src, bytes_, cudaMemcpyHostToDevice, stream),
                        "raw upload");
            }

            void zero(cudaStream_t stream)
            {
                if (bytes_ == 0)
                    return;
                cuda_ok(cudaMemsetAsync(data_, 0, bytes_, stream), "raw zero");
            }

            void download(void *dst) const
            {
                if (bytes_ == 0)
                    return;
                cuda_ok(cudaMemcpy(dst, data_, bytes_, cudaMemcpyDeviceToHost), "raw download");
            }

            void *data()
            {
                return data_;
            }
            const void *data() const
            {
                return data_;
            }
            std::size_t bytes() const
            {
                return bytes_;
            }

          private:
            void *data_ = nullptr;
            std::size_t bytes_ = 0;
        };

        // ============================================================================
        //  重建项：宿主与设备共享的数学原语
        // ============================================================================

        /// 一个格点上与方向无关的重建输入，字段与宿主侧同名。
        template <int D> using DeviceTerms = dynamics::moment_math::MomentTerms<D, real_t>;

        /// 逐节点体力场的设备视图。`fx/fy/fz` 为空时回退到均匀体力，调用方
        /// 仍按原有标量路径运行；非空时每个节点直接按平坦下标取自己的力。
        struct DeviceNodeForce
        {
            const real_t *force_x = nullptr;
            const real_t *force_y = nullptr;
            const real_t *force_z = nullptr;

            __device__ __forceinline__ bool present() const
            {
                return force_x != nullptr;
            }

            __device__ __forceinline__ void load(Index n, real_t out[3]) const
            {
                if (force_x != nullptr)
                {
                    out[0] = force_x[n];
                    out[1] = force_y[n];
                    out[2] = force_z[n];
                }
                else
                {
                    out[0] = real_t(0);
                    out[1] = real_t(0);
                    out[2] = real_t(0);
                }
            }

            __device__ __forceinline__ bool load_nonzero(Index n, real_t out[3]) const
            {
                load(n, out);
                return out[0] != real_t(0) || out[1] != real_t(0) || out[2] != real_t(0);
            }
        };

        __device__ __forceinline__ bool force_nonzero(const real_t f[3])
        {
            return f[0] != real_t(0) || f[1] != real_t(0) || f[2] != real_t(0);
        }

        /// 读取节点体力：逐节点场优先，否则使用均匀体力分量。
        __device__ __forceinline__ bool resolve_node_force(const DeviceNodeForce &field, Index n,
                                                           real_t uniform_x, real_t uniform_y,
                                                           real_t uniform_z, real_t out[3])
        {
            if (field.present())
                return field.load_nonzero(n, out);
            out[0] = uniform_x;
            out[1] = uniform_y;
            out[2] = uniform_z;
            return force_nonzero(out);
        }

        /// 从 shared（gather）读出的 (rho, u, pi) 构造重建项；三阶分量由 collide
        /// 落盘后按方向读取，不在这里重算。
        template <int D, bool ORDER3>
        __device__ __forceinline__ DeviceTerms<D> build_terms(real_t rho, real_t u0, real_t u1,
                                                              real_t u2v, const real_t *pi,
                                                              const real_t *t3_in)
        {
            const real_t u[3] = {u0, D >= 2 ? u1 : real_t(0), D >= 3 ? u2v : real_t(0)};
            DeviceTerms<D> t =
                dynamics::moment_math::make_moment_terms<D, real_t>(rho, u, pi, false);
            if constexpr (ORDER3)
            {
                t.third_order = rho > real_t(0);
                if (t.third_order)
                    for (int c = 0; c < DeviceTerms<D>::n_t3; ++c)
                        t.t3[c] = t3_in[c];
            }
            return t;
        }

        /// 三阶分量由本点的 (rho, u, pi) 现场算出，而不是读 collide 落盘的缓存；
        /// 稀疏的 cut link 壁面走这条路径重建。
        template <int D, bool ORDER3>
        __device__ __forceinline__ DeviceTerms<D> make_node_terms(real_t rho, const real_t *u,
                                                                  const real_t *pi)
        {
            return dynamics::moment_math::make_moment_terms<D, real_t>(rho, u, pi,
                                                                       ORDER3 && rho > real_t(0));
        }

        // ============================================================================
        //  第一段：collide
        // ============================================================================

        /// 节点局部松弛。与 CPU 侧 BgkCollision::prepare / CentralMomentCollision 的
        /// 节点体一致：读 (rho, u, Pi)，写 pi_post 与 omega_eff，有力时再叠加 Guo 增量。
        /// 三阶重构还要用三阶张量，它同样只依赖本点，所以在这里算一次落盘。
        ///
        /// 固体点整点跳过：CPU 侧的 gather 与壁面遍历都不读固体点的 pi_post / 三阶
        /// 分量（反弹值是流体点上的量），跳过既是正确的，也省掉一次无用的松弛。
        /// HAS_SOLID 是编译期开关：没有固体几何时这一句直接消失，周期算例的吞吐不受
        /// 影响。
        template <class Lattice, MomentGpuCollision KIND, MomentGpuSgs SGS, bool ORDER3,
                  bool HAS_SOLID>
        __global__ void __launch_bounds__(256)
            moment_collide_kernel(const real_t *__restrict__ macro_in,
                                  const real_t *__restrict__ pi_in, real_t *__restrict__ pi_post,
                                  real_t *__restrict__ omega_eff, real_t *__restrict__ t3_out,
                                  const std::uint8_t *__restrict__ solid, Index num_nodes,
                                  Index stride, real_t omega, real_t smag_cs, real_t wale_cw,
                                  real_t force_x, real_t force_y, real_t force_z,
                                  const real_t *__restrict__ force_field_x,
                                  const real_t *__restrict__ force_field_y,
                                  const real_t *__restrict__ force_field_z)
        {
            constexpr int D = Lattice::D;
            constexpr int NPI = D * (D + 1) / 2;
            constexpr int NT3 = (D == 2) ? 2 : 7;

            const Index n = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (n >= num_nodes)
                return;
            if constexpr (HAS_SOLID)
            {
                if (solid[n])
                    return;
            }

            const real_t rho = macro_in[n];
            real_t u[3] = {real_t(0), real_t(0), real_t(0)};
            for (int d = 0; d < D; ++d)
                u[d] = macro_in[static_cast<Index>(1 + d) * stride + n];

            real_t pi[NPI];
            for (int c = 0; c < NPI; ++c)
                pi[c] = pi_in[static_cast<Index>(c) * stride + n];

            // 亚格子模型的有效松弛率：与宿主共用 moment_math::effective_omega，应变率
            // 估计、涡粘截断与求值顺序只有一份定义。
            real_t omega_node = omega;
            if constexpr (SGS != MomentGpuSgs::None)
            {
                core::Tensor2<D, real_t> pi_tensor;
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b)
                        pi_tensor(a, b) = pi[pidx<D>(a, b)];
                if constexpr (SGS == MomentGpuSgs::Smagorinsky)
                {
                    omega_node =
                        dynamics::moment_math::effective_omega<Lattice, dynamics::SmagorinskySgs,
                                                               true>(
                            rho, pi_tensor, omega, dynamics::SmagorinskySgs(smag_cs));
                }
                else
                {
                    omega_node =
                        dynamics::moment_math::effective_omega<Lattice, dynamics::WaleSgs, true>(
                            rho, pi_tensor, omega, dynamics::WaleSgs(wale_cw));
                }
            }

            // 松弛：BGK、CentralMoment 与 Cumulant 都走宿主同一份规则函数。
            real_t relaxed[NPI];
            if constexpr (KIND == MomentGpuCollision::Bgk)
            {
                dynamics::rules::relax_pi<Lattice>(pi, omega_node, relaxed);
            }
            else if constexpr (KIND == MomentGpuCollision::CentralMoment)
            {
                dynamics::rules::central_moment::relax_pi<Lattice>(pi, omega_node, relaxed);
            }
            else
            {
                dynamics::rules::cumulant::relax_pi<Lattice>(pi, omega_node, relaxed);
            }

            omega_eff[n] = omega_node;

            // 后碰撞速度：有力时就是 CPU rules::post_velocity 的结果，gather 的平衡态
            // 与三阶项都以它为准。
            real_t u_terms[3] = {u[0], u[1], u[2]};

            // Guo 源对二阶矩的增量。与 CPU stage_i_collide 的加力分支同式，半力系数
            // 使用该点实际生效的 omega_eff（与 CPU moment_pi_increment 一致）。
            const DeviceNodeForce force_field{force_field_x, force_field_y, force_field_z};
            real_t force[3];
            const bool has_force =
                resolve_node_force(force_field, n, force_x, force_y, force_z, force);
            if (has_force && rho > real_t(0))
            {
                real_t u_phys[3];
                real_t u_post[3];
                dynamics::rules::effective_velocity<Lattice>(rho, u, force, u_phys);
                dynamics::rules::post_velocity<Lattice>(rho, u, force, u_post);
                for (int d = 0; d < D; ++d)
                    u_terms[d] = u_post[d];

                real_t increment[NPI];
                dynamics::rules::moment_pi_increment<Lattice>(rho, u, u_phys, u_post, force,
                                                              omega_node, increment);
                for (int c = 0; c < NPI; ++c)
                    relaxed[c] += increment[c];
            }

            for (int c = 0; c < NPI; ++c)
                pi_post[static_cast<Index>(c) * stride + n] = relaxed[c];

            // 三阶张量：同一个点只会被它的 19 个下游邻居各用一次，放在这里算一次，
            // gather 直接读，省掉每个方向一次重算和一次除法。
            if constexpr (ORDER3)
            {
                real_t t3[NT3] = {};
                if (rho > real_t(0))
                    dynamics::moment_math::compute_third_order<D>(rho, u_terms, relaxed, t3);
                for (int c = 0; c < NT3; ++c)
                    t3_out[static_cast<Index>(c) * stride + n] = t3[c];
            }
        }

        // ============================================================================
        //  第二段：gather_tile
        // ============================================================================
        //
        //  一个 block 负责 TX×TY×TZ 个格点，shared 里存 (TX+2)×(TY+2)×(TZ+2) 个
        //  halo 单元的（rho, u, Pi_post）共 10 个分量：这些就是重建一个点所需的全部
        //  输入，方向循环里现场做投影。三阶分量不占 shared，由 collide 落盘、按方向
        //  从全局读（命中 L2），这样 shared 只占 80 B/单元。
        //
        //  3D 取 8×8×4（256 个内部点、600 个 halo 单元 = 48 KB，在 Turing 的默认
        //  上限内）。试过 8×8×6 + 384 线程（62.5 KB、12 warp/SM），实测与 8×8×4
        //  持平：这个内核是 FP64 算力受限，不是占用率受限。
        //
        //  边界按周期回绕；非周期面上越界的 halo 单元与固体同义（不可用，来源方向
        //  贡献为零）。固体单元在 shared 的 rho 槽里写成 kSolidRho：流体密度恒正，
        //  所以这一个标记同时表达了两件 CPU 侧的判断——“本点是固体就不写下一层”、
        //  “源点不可用（固体或域外）的方向贡献为零”。后者的壁面份额由 cut link 内核
        //  补上，面节点本身照常由 gather 写，随后被补丁内核或宿主 sweep 覆盖。

        /// shared 里固体单元的密度槽标记。只有发散态才会出现非正密度，而那种步会被
        /// 发散标志整体拒绝，所以这个标记不会和真实的流体密度撞车。
        constexpr real_t kSolidRho = real_t(-1);

        template <int D> struct TileShape
        {
            static constexpr int TX = (D == 3) ? 8 : 32;
            static constexpr int TY = (D == 3) ? 8 : 8;
            static constexpr int TZ = (D == 3) ? 4 : 1;
            static constexpr int HX = TX + 2;
            static constexpr int HY = TY + 2;
            static constexpr int HZ = (D == 3) ? TZ + 2 : 1;
            static constexpr int SH = HX * HY * HZ;
            static constexpr int NMACRO = 1 + D;
            static constexpr int NCELL = TX * TY * TZ;
            static constexpr int THREADS = ((NCELL + 31) / 32) * 32;
        };

        template <class Lattice, bool ORDER3, bool MASKED>
        __global__ void __launch_bounds__(256) moment_gather_tile_kernel(
            real_t *__restrict__ macro_out, real_t *__restrict__ pi_out,
            const real_t *__restrict__ macro_in, const real_t *__restrict__ pi_post,
            const real_t *__restrict__ t3_in, const std::uint8_t *__restrict__ solid,
            const std::uint8_t *__restrict__ owned, const domain::BlockTransform transform,
            Index stride, real_t force_x, real_t force_y, real_t force_z, int *__restrict__ diverge,
            int tile_phase, const real_t *__restrict__ force_field_x,
            const real_t *__restrict__ force_field_y, const real_t *__restrict__ force_field_z)
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;
            constexpr int NPI = D * (D + 1) / 2;
            constexpr int NT3 = (D == 2) ? 2 : 7;
            using tile = TileShape<D>;
            constexpr int SH = tile::SH;
            constexpr int NMACRO = tile::NMACRO;
            const int nx = transform.nx;
            const int ny = transform.ny;
            const int nz = transform.nz;
            const bool per_x = transform.wraps_within_block(0);
            const bool per_y = transform.wraps_within_block(1);
            const bool per_z = transform.wraps_within_block(2);

            const int tx = static_cast<int>(blockIdx.x) * tile::TX;
            const int ty = static_cast<int>(blockIdx.y) * tile::TY;
            const int tz = static_cast<int>(blockIdx.z) * tile::TZ;

            // Uniform block-level early exit splits tiles strictly into interior
            // (safe during in-flight MPI halo) and boundary (runs after EndHalo)
            // without extra template instantiations.
            if (tile_phase != 0)
            {
                const int halo_x = transform.halo(0);
                const int halo_y = D >= 2 ? transform.halo(1) : 0;
                const int halo_z = D >= 3 ? transform.halo(2) : 0;
                bool is_interior = true;
                if (!per_x && (tx - 1 < halo_x || tx + tile::TX + 1 > nx - halo_x))
                    is_interior = false;
                if (D >= 2 && !per_y && (ty - 1 < halo_y || ty + tile::TY + 1 > ny - halo_y))
                    is_interior = false;
                if (D >= 3 && !per_z && (tz - 1 < halo_z || tz + tile::TZ + 1 > nz - halo_z))
                    is_interior = false;
                if (tile_phase == 1 && !is_interior)
                    return;
                if (tile_phase == 2 && is_interior)
                    return;
            }

            extern __shared__ real_t sm[];

            // ---- 1) halo 填充：把 tile 外一圈的 (rho, u, Pi_post) 搬进 shared ----
            for (int i = threadIdx.x; i < SH; i += blockDim.x)
            {
                const int hx = i % tile::HX;
                const int hy = (i / tile::HX) % tile::HY;
                const int hz = i / (tile::HX * tile::HY);

                int global_x = tx + hx - 1;
                int global_y = ty + hy - 1;
                int global_z = tz + hz - 1;
                // 周期轴回绕，非周期轴越界即“不可用”——与 CPU build_topology 里把
                // 非周期 ghost 记成不可用是同一条判据。
                bool available = true;
                if (global_x < 0 || global_x >= nx)
                {
                    if (per_x)
                        global_x = (global_x < 0) ? global_x + nx : global_x - nx;
                    else
                        available = false;
                }
                if (D >= 2 && (global_y < 0 || global_y >= ny))
                {
                    if (per_y)
                        global_y = (global_y < 0) ? global_y + ny : global_y - ny;
                    else
                        available = false;
                }
                if (D >= 3 && (global_z < 0 || global_z >= nz))
                {
                    if (per_z)
                        global_z = (global_z < 0) ? global_z + nz : global_z - nz;
                    else
                        available = false;
                }
                else if constexpr (D < 3)
                    global_z = 0;

                if (!available)
                {
                    // 中心单元永远不会落到这里（tile 一定在域内），所以整单元一个标记
                    // 就够：内层循环看到负密度直接跳过。
                    sm[i] = kSolidRho;
                    continue;
                }

                const Index n = static_cast<Index>(global_x) +
                                static_cast<Index>(nx) *
                                    (static_cast<Index>(global_y) +
                                     static_cast<Index>(ny) * static_cast<Index>(global_z));

                sm[i] = macro_in[n];
                if constexpr (MASKED)
                {
                    if (solid[n])
                        sm[i] = kSolidRho;
                }
                for (int d = 0; d < D; ++d)
                    sm[static_cast<Index>(1 + d) * SH + i] =
                        macro_in[static_cast<Index>(1 + d) * stride + n];
                for (int c = 0; c < NPI; ++c)
                    sm[static_cast<Index>(NMACRO + c) * SH + i] =
                        pi_post[static_cast<Index>(c) * stride + n];
            }
            __syncthreads();

            const DeviceNodeForce force_field{force_field_x, force_field_y, force_field_z};
            const bool has_uniform_force =
                force_x != real_t(0) || force_y != real_t(0) || force_z != real_t(0);
            const real_t uniform_force[3] = {force_x, force_y, force_z};
            constexpr real_t cs2 = Lattice::cs_sq;

            // ---- 2) 每个内部格点按方向累加 ----
            for (int i = threadIdx.x; i < tile::NCELL; i += blockDim.x)
            {
                const int lx = i % tile::TX;
                const int ly = (i / tile::TX) % tile::TY;
                const int lz = i / (tile::TX * tile::TY);

                const int global_x = tx + lx;
                const int global_y = ty + ly;
                const int global_z = tz + lz;
                if (global_x >= nx)
                    continue;
                if constexpr (D >= 2)
                    if (global_y >= ny)
                        continue;
                if constexpr (D >= 3)
                    if (global_z >= nz)
                        continue;

                // z 轴在 2D 下没有 halo 层，因此内部偏移按轴取 0/1。
                constexpr int ZOFF = (D >= 3) ? 1 : 0;

                // 固体点：CPU 的 gather_node 直接返回，下一层保持原样。shared 的中心
                // 单元已经带标记，所以这里只需一个比较。
                const int center = (lx + 1) + tile::HX * ((ly + 1) + tile::HY * (lz + ZOFF));
                if constexpr (MASKED)
                {
                    if (sm[center] < real_t(0))
                        continue;
                }

                const Index n = static_cast<Index>(global_x) +
                                static_cast<Index>(nx) *
                                    (static_cast<Index>(global_y) +
                                     static_cast<Index>(ny) * static_cast<Index>(global_z));
                // 归属掩码只决定这个点是否写出下一层；非归属的 halo 或物理面点仍要
                // 参与上面的 shared 装载，因为它们是内部点的合法邻居。
                if (owned != nullptr && owned[n] == 0)
                    continue;

                real_t sum_rho = real_t(0);
                real_t sum_u[3] = {real_t(0), real_t(0), real_t(0)};
                real_t sum_m[3][3] = {{real_t(0), real_t(0), real_t(0)},
                                      {real_t(0), real_t(0), real_t(0)},
                                      {real_t(0), real_t(0), real_t(0)}};

#pragma unroll
                for (int dir = 0; dir < Q; ++dir)
                {
                    const int c0 = Lattice::c_at(dir, 0);
                    const int c1 = D >= 2 ? Lattice::c_at(dir, 1) : 0;
                    const int c2 = D >= 3 ? Lattice::c_at(dir, 2) : 0;

                    // 源点 = 本点 - c（与 CPU dir_offset 的符号一致）。
                    const int sx = lx + 1 - c0;
                    const int sy = ly + 1 - c1;
                    const int sz = lz + ZOFF - c2;
                    const int s = sx + tile::HX * (sy + tile::HY * sz);

                    // 固体源点与域外源点：CPU 的 gather 让这个方向贡献零，壁面份额由
                    // cut link 内核补。标记写在 shared 的 rho 槽里，所以这里只多一次
                    // 比较。
                    const real_t rho_n = sm[s];
                    if constexpr (MASKED)
                    {
                        if (rho_n < real_t(0))
                            continue;
                    }
                    real_t u_n[3];
                    for (int d = 0; d < D; ++d)
                        u_n[d] = sm[static_cast<Index>(1 + d) * SH + s];
                    real_t force[3];
                    bool has_force = has_uniform_force;
                    if (force_field.present())
                    {
                        int fxg = global_x - c0;
                        int fyg = global_y - c1;
                        int fzg = global_z - c2;
                        if (fxg < 0)
                            fxg += nx;
                        else if (fxg >= nx)
                            fxg -= nx;
                        if constexpr (D >= 2)
                        {
                            if (fyg < 0)
                                fyg += ny;
                            else if (fyg >= ny)
                                fyg -= ny;
                        }
                        else
                            fyg = 0;
                        if constexpr (D >= 3)
                        {
                            if (fzg < 0)
                                fzg += nz;
                            else if (fzg >= nz)
                                fzg -= nz;
                        }
                        else
                            fzg = 0;
                        const Index nf = static_cast<Index>(fxg) +
                                         static_cast<Index>(nx) *
                                             (static_cast<Index>(fyg) +
                                              static_cast<Index>(ny) * static_cast<Index>(fzg));
                        has_force = force_field.load_nonzero(nf, force);
                    }
                    else
                    {
                        force[0] = uniform_force[0];
                        force[1] = uniform_force[1];
                        force[2] = uniform_force[2];
                    }
                    if (has_force && rho_n > real_t(0))
                        dynamics::rules::post_velocity<Lattice>(rho_n, u_n, force, u_n);

                    real_t pi_n[NPI];
                    for (int c = 0; c < NPI; ++c)
                        pi_n[c] = sm[static_cast<Index>(NMACRO + c) * SH + s];

                    // 三阶分量从全局读（collide 刚刚写过，命中 L2）。它按分量主序存
                    // 放，所以源点下标要按全局坐标回绕一次。
                    real_t t3_n[NT3] = {};
                    if constexpr (ORDER3)
                    {
                        int sxg = global_x - c0;
                        int syg = global_y - c1;
                        int szg = global_z - c2;
                        sxg = (sxg < 0) ? sxg + nx : ((sxg >= nx) ? sxg - nx : sxg);
                        syg = (syg < 0) ? syg + ny : ((syg >= ny) ? syg - ny : syg);
                        if constexpr (D >= 3)
                            szg = (szg < 0) ? szg + nz : ((szg >= nz) ? szg - nz : szg);
                        else
                            szg = 0;
                        const Index n_src = static_cast<Index>(sxg) +
                                            static_cast<Index>(nx) *
                                                (static_cast<Index>(syg) +
                                                 static_cast<Index>(ny) * static_cast<Index>(szg));
                        for (int c = 0; c < NT3; ++c)
                            t3_n[c] = t3_in[static_cast<Index>(c) * stride + n_src];
                    }

                    const DeviceTerms<D> terms =
                        build_terms<D, ORDER3>(rho_n, u_n[0], u_n[1], u_n[2], pi_n, t3_n);
                    const real_t f = dynamics::moment_math::post_value<Lattice>(terms, dir);

                    // 与 CPU gather_node 的 add() 同序累加，保持逐位一致的下限误差
                    const real_t rc0 = static_cast<real_t>(c0);
                    const real_t rc1 = static_cast<real_t>(c1);
                    const real_t rc2 = static_cast<real_t>(c2);

                    sum_rho += f;
                    sum_u[0] += f * rc0;
                    sum_m[0][0] += f * rc0 * rc0;
                    if constexpr (D >= 2)
                    {
                        sum_u[1] += f * rc1;
                        sum_m[0][1] += f * rc0 * rc1;
                        sum_m[1][1] += f * rc1 * rc1;
                    }
                    if constexpr (D >= 3)
                    {
                        sum_u[2] += f * rc2;
                        sum_m[0][2] += f * rc0 * rc2;
                        sum_m[1][2] += f * rc1 * rc2;
                        sum_m[2][2] += f * rc2 * rc2;
                    }
                }

                const real_t rho = sum_rho;
                real_t u[3] = {real_t(0), real_t(0), real_t(0)};
                for (int d = 0; d < D; ++d)
                    u[d] = sum_u[d] / rho;

                macro_out[n] = rho;
                for (int d = 0; d < D; ++d)
                    macro_out[static_cast<Index>(1 + d) * stride + n] = u[d];
                for (int a = 0; a < D; ++a)
                    for (int b = a; b < D; ++b)
                        pi_out[static_cast<Index>(pidx<D>(a, b)) * stride + n] =
                            sum_m[a][b] -
                            rho * (cs2 * (a == b ? real_t(1) : real_t(0)) + u[a] * u[b]);

                // MomentScheme 的 Swap 只在宿主看不到非有限值时提交；发散标志负责
                // 把这一步的行刑结果告诉宿主。
                if (!isfinite(rho))
                    atomicOr(diverge, 1);
            }
        }

        // ============================================================================
        //  halo 打包/解包：设备侧交换载荷与 ghost 缓存刷新
        // ============================================================================
        //
        // 载荷布局与宿主 MomentHaloPack 一致：每个节点依次是 rho、D 个速度、n_pi 个
        // pi_post、omega_eff。发送节点需要的是后碰撞状态；固体发送节点没有碰撞结果，
        // 写当前层的 rho/u、零 pi 与分子 omega，既不读未初始化内存，也与宿主 kernel
        // 构造时的初值一致。
        //
        // 解包除了写回当前层的 rho/u、pi_post 与 omega_eff，还要重算三阶缓存：宿主
        // 在 gather 里按节点现场算三阶项，设备把三阶项缓存在全局数组里，ghost 点的
        // t3 不刷新时 gather 会读到交换前的值。

        template <class Lattice>
        __global__ void __launch_bounds__(256)
            moment_halo_pack_kernel(const real_t *__restrict__ macro_in,
                                    const real_t *__restrict__ pi_post,
                                    const real_t *__restrict__ omega_eff,
                                    const std::uint8_t *__restrict__ solid,
                                    const Index *__restrict__ nodes, Index count, Index stride,
                                    int payload, real_t omega, real_t *__restrict__ out)
        {
            constexpr int D = Lattice::D;
            constexpr int NPI = D * (D + 1) / 2;
            const Index slot = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (slot >= count)
                return;

            const Index n = nodes[slot];
            real_t *dst = out + slot * static_cast<Index>(payload);
            dst[0] = macro_in[n];
            for (int d = 0; d < D; ++d)
                dst[1 + d] = macro_in[static_cast<Index>(1 + d) * stride + n];

            const bool is_solid = solid != nullptr && solid[n] != 0;
            for (int c = 0; c < NPI; ++c)
                dst[1 + D + c] = is_solid ? real_t(0) : pi_post[static_cast<Index>(c) * stride + n];
            dst[1 + D + NPI] = is_solid ? omega : omega_eff[n];
        }

        template <class Lattice, bool ORDER3>
        __global__ void __launch_bounds__(256)
            moment_halo_unpack_kernel(const real_t *__restrict__ in,
                                      const Index *__restrict__ nodes, Index count, Index stride,
                                      int payload, real_t *__restrict__ macro_out,
                                      real_t *__restrict__ pi_post, real_t *__restrict__ omega_eff,
                                      real_t *__restrict__ t3_out, real_t force_x, real_t force_y,
                                      real_t force_z, const real_t *__restrict__ force_field_x,
                                      const real_t *__restrict__ force_field_y,
                                      const real_t *__restrict__ force_field_z)
        {
            constexpr int D = Lattice::D;
            constexpr int NPI = D * (D + 1) / 2;
            constexpr int NT3 = (D == 2) ? 2 : 7;
            const Index slot = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (slot >= count)
                return;

            const Index n = nodes[slot];
            const real_t *src = in + slot * static_cast<Index>(payload);
            const real_t rho = src[0];
            macro_out[n] = rho;
            real_t u[3] = {src[1], D >= 2 ? src[2] : real_t(0), D >= 3 ? src[3] : real_t(0)};
            for (int d = 0; d < D; ++d)
                macro_out[static_cast<Index>(1 + d) * stride + n] = u[d];
            for (int c = 0; c < NPI; ++c)
                pi_post[static_cast<Index>(c) * stride + n] = src[1 + D + c];
            omega_eff[n] = src[1 + D + NPI];

            if constexpr (ORDER3)
            {
                real_t t3_local[NT3] = {};
                if (rho > real_t(0))
                {
                    const DeviceNodeForce force_field{force_field_x, force_field_y, force_field_z};
                    real_t force[3];
                    if (resolve_node_force(force_field, n, force_x, force_y, force_z, force))
                        dynamics::rules::post_velocity<Lattice>(rho, u, force, u);
                    real_t pi_local[NPI];
                    for (int c = 0; c < NPI; ++c)
                        pi_local[c] = src[1 + D + c];
                    dynamics::moment_math::compute_third_order<D>(rho, u, pi_local, t3_local);
                }
                for (int c = 0; c < NT3; ++c)
                    t3_out[static_cast<Index>(c) * stride + n] = t3_local[c];
            }
        }

        // ============================================================================
        //  第三段：cut link 壁面
        // ============================================================================
        //
        //  CPU 侧 apply_cut_link_wall 按 link 表顺序逐条走：目标点相同的那几条 link
        //  依次作用在下一层的临时矩上，于是同一目标点的累加顺序就是它们在表里的相对
        //  顺序。设备上先按目标点把 link 分组、组内保持原顺序，一个线程负责一个目标
        //  点的全部 link，就复现了同一个加法顺序——不需要 atomicAdd，也不可能因为
        //  线程调度而改变结果。

        /// 设备侧的一条 cut link。`record` 是它在有效 link 序列里的下标，也就是壁面
        /// 力记录的落点；有效 link 的顺序与宿主 link 表一致。
        struct DeviceWallLink
        {
            Index target;  ///< 流体侧节点（全局下标）
            int record;    ///< 有效 link 下标（壁面力记录槽）
            int direction; ///< 由壁指向流体的格子方向
            int zone;      ///< zone 标签，< 0 表示不计入任何 zone
            real_t q;      ///< 到壁面的无量纲距离
        };

        /// 沿 +c_i 走一步：只有块内可回绕的周期轴回绕，其余轴越界返回 false。
        /// q < 1/2 时取壁外一层的值要用，越界时调用方保留原来的 f_opp（与 CPU
        /// detail::step() 的 false 分支一致）。
        __device__ __forceinline__ bool step_forward(int global_x, int global_y, int global_z,
                                                     int c0, int c1, int c2,
                                                     const domain::BlockTransform &transform,
                                                     Index &out)
        {
            const int nx = transform.nx;
            const int ny = transform.ny;
            const int nz = transform.nz;
            const bool per_x = transform.wraps_within_block(0);
            const bool per_y = transform.wraps_within_block(1);
            const bool per_z = transform.wraps_within_block(2);
            int x = global_x + c0;
            int y = global_y + c1;
            int z = global_z + c2;
            if (x < 0)
            {
                if (!per_x)
                    return false;
                x += nx;
            }
            else if (x >= nx)
            {
                if (!per_x)
                    return false;
                x -= nx;
            }
            if (y < 0)
            {
                if (!per_y)
                    return false;
                y += ny;
            }
            else if (y >= ny)
            {
                if (!per_y)
                    return false;
                y -= ny;
            }
            if (z < 0)
            {
                if (!per_z)
                    return false;
                z += nz;
            }
            else if (z >= nz)
            {
                if (!per_z)
                    return false;
                z -= nz;
            }
            out = static_cast<Index>(x) +
                  static_cast<Index>(nx) *
                      (static_cast<Index>(y) + static_cast<Index>(ny) * static_cast<Index>(z));
            return true;
        }

        /// 一个线程处理一个目标点的全部 cut link：
        ///   1) 重建这条 link 上的反弹值（q<1/2 用壁外一层做线性混合，否则用两侧的
        ///      后碰撞值）；
        ///   2) 移动壁的速度把反射值再减一项；
        ///   3) 把 f * {1, c, c c} 直接加到目标点的临时矩上（矩对分布是线性的）；
        ///   4) 把同一 link 的动量交换写成壁面力记录。
        ///
        /// `records` 是记录主序（记录 r 的 link j 落在 r * num_records + j），这样后面
        /// 的归约对每条记录都是合并访问。
        template <class Lattice, bool ORDER3>
        __global__ void __launch_bounds__(256) moment_cut_link_wall_kernel(
            const real_t *__restrict__ macro_in, const real_t *__restrict__ pi_post,
            real_t *__restrict__ macro_out, real_t *__restrict__ pi_out,
            const std::uint8_t *__restrict__ solid, const DeviceWallLink *__restrict__ links,
            const Index *__restrict__ nodes, const int *__restrict__ offsets, int num_wall_nodes,
            const real_t *__restrict__ zone_velocity, int num_zones,
            const domain::BlockTransform transform, Index stride, real_t force_x, real_t force_y,
            real_t force_z, real_t *__restrict__ records, int num_records,
            int *__restrict__ diverge, const real_t *__restrict__ force_field_x,
            const real_t *__restrict__ force_field_y, const real_t *__restrict__ force_field_z)
        {
            constexpr int D = Lattice::D;
            constexpr int NPI = D * (D + 1) / 2;
            constexpr real_t cs2 = Lattice::cs_sq;
            const int nx = transform.nx;
            const int ny = transform.ny;
            const int nz = transform.nz;

            const int slot = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (slot >= num_wall_nodes)
                return;

            const int begin = offsets[slot];
            const int end = offsets[slot + 1];
            if (begin >= end)
                return;

            const Index target = nodes[slot];

            // 目标点下一层的临时矩（gather 刚写完），壁面贡献逐条累加上去。
            real_t rho0 = macro_out[target];
            real_t u0[3] = {real_t(0), real_t(0), real_t(0)};
            for (int d = 0; d < D; ++d)
                u0[d] = macro_out[static_cast<Index>(1 + d) * stride + target];
            real_t pi0[NPI];
            for (int c = 0; c < NPI; ++c)
                pi0[c] = pi_out[static_cast<Index>(c) * stride + target];

            // cur 侧：后碰撞速度（有力时加 F/rho）与松弛后的 Pi，与 CPU node_terms()
            // 一致；同一目标点的全部 link 共用这一份重建项。
            const DeviceNodeForce force_field{force_field_x, force_field_y, force_field_z};
            real_t force[3];
            const bool has_force =
                resolve_node_force(force_field, target, force_x, force_y, force_z, force);
            const real_t rho_c = macro_in[target];
            real_t u_c[3] = {real_t(0), real_t(0), real_t(0)};
            for (int d = 0; d < D; ++d)
                u_c[d] = macro_in[static_cast<Index>(1 + d) * stride + target];
            if (has_force && rho_c > real_t(0))
                dynamics::rules::post_velocity<Lattice>(rho_c, u_c, force, u_c);

            real_t pi_c[NPI];
            for (int c = 0; c < NPI; ++c)
                pi_c[c] = pi_post[static_cast<Index>(c) * stride + target];
            const DeviceTerms<D> terms = make_node_terms<D, ORDER3>(rho_c, u_c, pi_c);

            // 目标点的格子坐标：壁面力的力矩与 q<1/2 的额外一层都要用。
            int global_x = 0;
            int global_y = 0;
            int global_z = 0;
            {
                Index rem = target;
                global_x = static_cast<int>(rem % static_cast<Index>(nx));
                rem /= static_cast<Index>(nx);
                global_y = static_cast<int>(rem % static_cast<Index>(ny));
                rem /= static_cast<Index>(ny);
                global_z = (D >= 3) ? static_cast<int>(rem % static_cast<Index>(nz)) : 0;
            }

            for (int j = begin; j < end; ++j)
            {
                const DeviceWallLink link = links[j];
                const int i = link.direction;
                const int op = Lattice::opp_at(i);
                const real_t q = fmin(fmax(link.q, real_t(1e-6)), real_t(1));

                real_t feq_opp = real_t(0);
                real_t neq_opp = real_t(0);
                dynamics::moment_math::post_value_parts<Lattice>(terms, op, feq_opp, neq_opp);
                const real_t f_opp = feq_opp + neq_opp;
                // 压力的唯一载体是平衡态里的各向同性项 w*rho；平衡态其余部分是
                // 动量通量，在曲面上不会抵消，算进压力会让压差阻力虚高。
                const real_t feq_iso = static_cast<real_t>(Lattice::w_at(op)) * rho_c;

                real_t bounced = real_t(0);
                real_t bounced_p = real_t(0);
                if (q < real_t(0.5))
                {
                    // 壁面比中点更靠近目标点：与沿 link 再走一步的那一层做线性混合。
                    // 这一步可能走出非周期面，那时 CPU 保留 f_opp，设备同样保留。
                    real_t f_opp_ff = f_opp;
                    real_t feq_iso_ff = feq_iso;
                    Index ff = 0;
                    const bool stepped =
                        step_forward(global_x, global_y, global_z, Lattice::c_at(i, 0),
                                     D >= 2 ? Lattice::c_at(i, 1) : 0,
                                     D >= 3 ? Lattice::c_at(i, 2) : 0, transform, ff);
                    if (stepped && !solid[ff])
                    {
                        const real_t rho_ff = macro_in[ff];
                        real_t u_ff[3] = {real_t(0), real_t(0), real_t(0)};
                        for (int d = 0; d < D; ++d)
                            u_ff[d] = macro_in[static_cast<Index>(1 + d) * stride + ff];
                        if (!force_field.present() && has_force && rho_ff > real_t(0))
                            dynamics::rules::post_velocity<Lattice>(rho_ff, u_ff, force, u_ff);
                        else if (force_field.present())
                        {
                            real_t force_ff[3];
                            if (force_field.load_nonzero(ff, force_ff) && rho_ff > real_t(0))
                                dynamics::rules::post_velocity<Lattice>(rho_ff, u_ff, force_ff,
                                                                        u_ff);
                        }

                        real_t pi_ff[NPI];
                        for (int c = 0; c < NPI; ++c)
                            pi_ff[c] = pi_post[static_cast<Index>(c) * stride + ff];

                        real_t neq_opp_ff = real_t(0);
                        real_t feq_tmp_ff = real_t(0);
                        const DeviceTerms<D> terms_ff =
                            make_node_terms<D, ORDER3>(rho_ff, u_ff, pi_ff);
                        dynamics::moment_math::post_value_parts<Lattice>(terms_ff, op, feq_tmp_ff,
                                                                         neq_opp_ff);
                        f_opp_ff = feq_tmp_ff + neq_opp_ff;
                        feq_iso_ff = static_cast<real_t>(Lattice::w_at(op)) * rho_ff;
                    }

                    bounced = real_t(2) * q * f_opp + (real_t(1) - real_t(2) * q) * f_opp_ff;
                    bounced_p = real_t(2) * q * feq_iso + (real_t(1) - real_t(2) * q) * feq_iso_ff;
                }
                else
                {
                    real_t feq_i = real_t(0);
                    real_t neq_i = real_t(0);
                    dynamics::moment_math::post_value_parts<Lattice>(terms, i, feq_i, neq_i);
                    const real_t f_i = feq_i + neq_i;
                    const real_t feq_iso_i = static_cast<real_t>(Lattice::w_at(i)) * rho_c;
                    const real_t inv_2q = real_t(1) / (real_t(2) * q);
                    bounced = inv_2q * f_opp + (real_t(2) * q - real_t(1)) * inv_2q * f_i;
                    bounced_p = (feq_iso + (real_t(2) * q - real_t(1)) * feq_iso_i) * inv_2q;
                }

                // 移动壁：link 方向由壁指向流体，所以入射方向是它的反向。速度为零的
                // zone（包括没有注册移动壁的情形）不产生附加动量。
                if (link.zone >= 0 && link.zone < num_zones)
                {
                    const real_t *u_wall = zone_velocity + static_cast<std::size_t>(3) * link.zone;
                    real_t cu = real_t(0);
                    real_t u2 = real_t(0);
                    for (int d = 0; d < D; ++d)
                    {
                        cu += static_cast<real_t>(Lattice::c_at(op, d)) * u_wall[d];
                        u2 += u_wall[d] * u_wall[d];
                    }
                    if (u2 > real_t(0))
                        bounced -=
                            real_t(2) * static_cast<real_t>(Lattice::w_at(op)) * rho_c * cu / cs2;
                }

                // add_moment_delta：矩线性，直接加权到 (rho, rho*u, Pi) 上。与 CPU 一样
                // 从当前（已被前面 link 更新过的）临时矩出发。
                real_t c[3] = {static_cast<real_t>(Lattice::c_at(i, 0)),
                               D >= 2 ? static_cast<real_t>(Lattice::c_at(i, 1)) : real_t(0),
                               D >= 3 ? static_cast<real_t>(Lattice::c_at(i, 2)) : real_t(0)};

                real_t m0[3][3] = {{real_t(0), real_t(0), real_t(0)},
                                   {real_t(0), real_t(0), real_t(0)},
                                   {real_t(0), real_t(0), real_t(0)}};
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b)
                        m0[a][b] = pi0[pidx<D>(a, b)] +
                                   rho0 * (cs2 * (a == b ? real_t(1) : real_t(0)) + u0[a] * u0[b]);

                const real_t rho1 = rho0 + bounced;
                real_t u1[3] = {real_t(0), real_t(0), real_t(0)};
                for (int d = 0; d < D; ++d)
                    u1[d] = (rho0 * u0[d] + bounced * c[d]) / rho1;

                rho0 = rho1;
                for (int d = 0; d < D; ++d)
                    u0[d] = u1[d];
                for (int a = 0; a < D; ++a)
                    for (int b = a; b < D; ++b)
                        pi0[pidx<D>(a, b)] =
                            m0[a][b] + bounced * c[a] * c[b] -
                            rho1 * (cs2 * (a == b ? real_t(1) : real_t(0)) + u1[a] * u1[b]);

                // 动量交换 = 入射 + 反射。q = 1/2 时两者相等，退化成阶梯壁的 2f；
                // 只有平衡态的各向同性部分是压力，其余（动量通量、松弛应力与壁面
                // 运动）一律报成粘性。
                const real_t flux = bounced + f_opp;
                const real_t flux_p = bounced_p + feq_iso;
                const real_t flux_v = flux - flux_p;

                real_t fvec[3] = {real_t(0), real_t(0), real_t(0)};
                real_t pvec[3] = {real_t(0), real_t(0), real_t(0)};
                real_t vvec[3] = {real_t(0), real_t(0), real_t(0)};
                for (int d = 0; d < D; ++d)
                {
                    const real_t cn = static_cast<real_t>(Lattice::c_at(op, d));
                    fvec[d] = flux * cn;
                    pvec[d] = flux_p * cn;
                    vvec[d] = flux_v * cn;
                }

                // 力矩关于格子原点；壁面在 link 上距流体 q 步。
                real_t r[3] = {static_cast<real_t>(global_x), static_cast<real_t>(global_y),
                               D >= 3 ? static_cast<real_t>(global_z) : real_t(0)};
                for (int d = 0; d < D; ++d)
                    r[d] -= q * static_cast<real_t>(Lattice::c_at(i, d));

                const real_t fxx = fvec[0];
                const real_t fyy = fvec[1];
                const real_t fzz = D >= 3 ? fvec[2] : real_t(0);
                const real_t moment[3] = {r[1] * fzz - r[2] * fyy, r[2] * fxx - r[0] * fzz,
                                          r[0] * fyy - r[1] * fxx};

                const std::size_t rec = static_cast<std::size_t>(link.record);
                const std::size_t nrec = static_cast<std::size_t>(num_records);
                for (int d = 0; d < D; ++d)
                {
                    records[static_cast<std::size_t>(d) * nrec + rec] = fvec[d];
                    records[static_cast<std::size_t>(D + d) * nrec + rec] = pvec[d];
                    records[static_cast<std::size_t>(2 * D + d) * nrec + rec] = vvec[d];
                }
                for (int k = 0; k < 3; ++k)
                    records[static_cast<std::size_t>(3 * D + k) * nrec + rec] = moment[k];
            }

            macro_out[target] = rho0;
            for (int d = 0; d < D; ++d)
                macro_out[static_cast<Index>(1 + d) * stride + target] = u0[d];
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b)
                    pi_out[static_cast<Index>(pidx<D>(a, b)) * stride + target] =
                        pi0[pidx<D>(a, b)];

            // 壁面也可能把一步算成非有限值（CPU 侧由 Swap 前的有限性检查兜住）。
            // gather 已经在同一批 launch 里复位过标志，这里只负责置位。
            if (!isfinite(rho0))
                atomicOr(diverge, 1);
        }

        /// 壁面力归约：先按固定模式在 block 内树形求和，再按 zone 逐个筛出来。
        /// 全程没有 atomicAdd，求和顺序只由下标决定，因此两次设备运行逐位相同。
        /// 输出布局与 WallForceSink::assign_flat 一致：记录 0 是总计，记录 1 + z 是
        /// zone z，每条记录 (force[D], pressure[D], viscous[D], moment[3])。
        template <int D>
        __global__ void __launch_bounds__(256)
            moment_wall_force_reduce_kernel(const real_t *__restrict__ records,
                                            const int *__restrict__ zone_of, int num_links,
                                            int num_zones, real_t *__restrict__ out)
        {
            constexpr int REC = 3 * D + 3;
            __shared__ real_t sm[256];

            const int tid = static_cast<int>(threadIdx.x);
            const int nthreads = static_cast<int>(blockDim.x);

            for (int entry = 0; entry <= num_zones; ++entry)
            {
                for (int r = 0; r < REC; ++r)
                {
                    const real_t *row = records + static_cast<std::size_t>(r) * num_links;
                    real_t acc = real_t(0);
                    for (int j = tid; j < num_links; j += nthreads)
                    {
                        if (entry > 0 && zone_of[j] != entry - 1)
                            continue;
                        acc += row[j];
                    }

                    sm[tid] = acc;
                    __syncthreads();
                    for (int s = nthreads >> 1; s > 0; s >>= 1)
                    {
                        if (tid < s)
                            sm[tid] += sm[tid + s];
                        __syncthreads();
                    }
                    if (tid == 0)
                        out[static_cast<std::size_t>(entry) * REC + r] = sm[0];
                }
            }
        }

        // ============================================================================
        //  第四段：非周期面补丁（入口 / 零梯度出口 / 对流出口 / 定压出口）
        // ============================================================================
        //
        //  一条记录一个节点，写下一层；四种算式与宿主侧对应类的 post_stream 逐行一致：
        //
        //    kind 0  入口：rho、u 取给定值，Pi 清零
        //    kind 1  零梯度：把 donor 的下一层（gather 刚写完）整份拷过来
        //    kind 2  对流：(cur + c * nxt[donor]) / (1 + c)，rho/u/Pi 同一支
        //    kind 3  定压出口：rho 取给定目标，u 与 Pi 取 donor 的下一层
        //
        //  与壁面内核先后有序：gather 写完下一层 -> 壁面纠正 -> 补丁，正是宿主侧
        //  Stream -> 壁面 -> ApplyBoundary 的顺序。

        /// 一个设备侧补丁条目。kind 的取值与 MomentGpuPatch::Kind 一一对应。
        struct DevicePatchEntry
        {
            Index node;
            Index donor;
            int kind;
            int has_donor;
            real_t rho;
            real_t velocity[3];
            real_t coefficient;
        };

        template <class Lattice>
        __global__ void __launch_bounds__(256)
            moment_patch_kernel(const real_t *__restrict__ macro_cur,
                                const real_t *__restrict__ pi_cur, real_t *__restrict__ macro_out,
                                real_t *__restrict__ pi_out,
                                const DevicePatchEntry *__restrict__ entries, int count,
                                Index stride)
        {
            constexpr int D = Lattice::D;
            constexpr int NPI = D * (D + 1) / 2;

            const int k = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k >= count)
                return;

            const DevicePatchEntry e = entries[k];
            const Index n = e.node;

            if (e.kind == 0)
            {
                macro_out[n] = e.rho;
                for (int d = 0; d < D; ++d)
                    macro_out[static_cast<Index>(1 + d) * stride + n] = e.velocity[d];
                for (int c = 0; c < NPI; ++c)
                    pi_out[static_cast<Index>(c) * stride + n] = real_t(0);
                return;
            }

            if (!e.has_donor)
                return;

            const Index dn = e.donor;

            if (e.kind == 1)
            {
                macro_out[n] = macro_out[dn];
                for (int d = 0; d < D; ++d)
                    macro_out[static_cast<Index>(1 + d) * stride + n] =
                        macro_out[static_cast<Index>(1 + d) * stride + dn];
                for (int c = 0; c < NPI; ++c)
                    pi_out[static_cast<Index>(c) * stride + n] =
                        pi_out[static_cast<Index>(c) * stride + dn];
                return;
            }

            if (e.kind == 3)
            {
                macro_out[n] = e.rho;
                for (int d = 0; d < D; ++d)
                    macro_out[static_cast<Index>(1 + d) * stride + n] =
                        macro_out[static_cast<Index>(1 + d) * stride + dn];
                for (int c = 0; c < NPI; ++c)
                    pi_out[static_cast<Index>(c) * stride + n] =
                        pi_out[static_cast<Index>(c) * stride + dn];
                return;
            }

            if (e.kind == 2)
            {
                // 对流出口：当前层与新一层的 donor 按 1:(c) 混合。
                const real_t c = e.coefficient;
                const real_t inv = real_t(1) / (real_t(1) + c);
                macro_out[n] = (macro_cur[n] + c * macro_out[dn]) * inv;
                for (int d = 0; d < D; ++d)
                {
                    const Index off = static_cast<Index>(1 + d) * stride;
                    macro_out[off + n] = (macro_cur[off + n] + c * macro_out[off + dn]) * inv;
                }
                for (int ci = 0; ci < NPI; ++ci)
                {
                    const Index off = static_cast<Index>(ci) * stride;
                    pi_out[off + n] = (pi_cur[off + n] + c * pi_out[off + dn]) * inv;
                }
            }
            // 未识别的补丁类型保持原值，不能落入对流公式：宿主与设备的类型编号
            // 一旦不一致，套用任何写入公式都会把节点状态改坏。
        }

        // ============================================================================
        //  宿主外壳：设备存储 + 三个 launch
        // ============================================================================

        constexpr int kThreads = 256;

        class MomentGpuEngineImpl final : public MomentGpuEngine
        {
          public:
            MomentGpuEngineImpl(const MomentGpuConfig &config, const MomentGpuHostLayers &layers)
                : cfg_(config), host_(layers)
            {
                if (cfg_.sgs != MomentGpuSgs::None && cfg_.sgs != MomentGpuSgs::Smagorinsky &&
                    cfg_.sgs != MomentGpuSgs::Wale)
                    throw std::invalid_argument(
                        "moment gpu: unsupported SGS model for the collide kernel");
                if (cfg_.halo_payload <= 0)
                    cfg_.halo_payload = 1 + cfg_.dimension + cfg_.n_pi + 1;
                const domain::BlockTransform &transform = cfg_.transform;
                if (transform.nx <= 0 || transform.ny <= 0 || transform.nz <= 0 ||
                    transform.global_nx <= 0 || transform.global_ny <= 0 ||
                    transform.global_nz <= 0)
                    throw std::invalid_argument(
                        "moment gpu: block transform local and global extents must be positive");
                if (transform.halo_x < 0 || transform.halo_y < 0 || transform.halo_z < 0)
                    throw std::invalid_argument(
                        "moment gpu: block transform halo must be non-negative");
                for (int axis = 0; axis < 3; ++axis)
                {
                    const int extent = transform.extent(axis);
                    const int halo = transform.halo(axis);
                    if (extent <= 2 * halo)
                        throw std::invalid_argument(
                            "moment gpu: block transform has no inner cells on axis " +
                            std::to_string(axis));
                }
                if (cfg_.num_nodes !=
                    static_cast<core::Index>(transform.nx) * transform.ny * transform.nz)
                    throw std::invalid_argument(
                        "moment gpu: transform extents disagree with the node count");
                for (int layer = 0; layer < 2; ++layer)
                {
                    macro_[layer].reset(cfg_.stride, cfg_.n_macro);
                    pi_[layer].reset(cfg_.stride, cfg_.n_pi);
                }
                pi_post_.reset(cfg_.stride, cfg_.n_pi);
                omega_.reset(cfg_.stride, 1);
                // 三阶分量只在 order≥3 时需要：collide 算一次、gather 每个方向读。
                const int n_t3 =
                    cfg_.reconstruction_order >= 3 ? ((cfg_.dimension == 2) ? 2 : 7) : 0;
                if (n_t3 > 0)
                    t3_.reset(cfg_.stride, n_t3);

                cuda_ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
                int current_device = 0;
                cuda_ok(cudaGetDevice(&current_device), "device query");
                halo_.create(current_device);
                cuda_ok(cudaMalloc(reinterpret_cast<void **>(&diverge_), sizeof(int)),
                        "diverge flag");
                cuda_ok(cudaMemsetAsync(diverge_, 0, sizeof(int), stream_), "diverge flag reset");
                cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&diverge_host_), sizeof(int),
                                      cudaHostAllocDefault),
                        "diverge host pinned flag");
                *diverge_host_ = 0;
                cuda_ok(cudaEventCreateWithFlags(&diverge_event_, cudaEventDisableTiming),
                        "diverge event");
                stability_interval_ =
                    cfg_.stability_check_interval > 1 ? cfg_.stability_check_interval : 1;

                // 局部回绕掩码与宿主 BlockTransform 契约一致：只有无 halo 且局部尺寸
                // 等于全局尺寸的周期轴才在块内按局部尺寸回绕，含 halo 的分解轴由
                // halo 交换提供跨块数据。
                int wrap_mask = transform.wraps_within_block(0) ? 1 : 0;
                if (cfg_.dimension >= 2 && transform.wraps_within_block(1))
                    wrap_mask |= 2;
                if (cfg_.dimension >= 3 && transform.wraps_within_block(2))
                    wrap_mask |= 4;
                const int full_mask = cfg_.dimension >= 3 ? 7 : 3;
                has_open_face_ = (wrap_mask & full_mask) != full_mask;

                // 几何：固体位图与 cut link 表在建引擎时整块拷到设备，之后不再变化。
                const std::size_t nodes = static_cast<std::size_t>(cfg_.num_nodes);
                if (cfg_.solid != nullptr)
                {
                    for (std::size_t i = 0; i < nodes && !has_solid_; ++i)
                        has_solid_ = cfg_.solid[i] != 0;
                }
                if (nodes > 0)
                {
                    solid_.reset(nodes * sizeof(std::uint8_t));
                    if (cfg_.solid != nullptr)
                        solid_.upload(cfg_.solid, stream_);
                    else
                        solid_.zero(stream_); // 没给位图就当作全流体
                    if (cfg_.owned != nullptr)
                    {
                        owned_.reset(nodes * sizeof(std::uint8_t));
                        owned_.upload(cfg_.owned, stream_);
                    }
                }
                build_wall_links();
                // gather 的两条判断（固体、域外）共用同一个 shared 标记位，所以只要
                // 有一个成立就走带掩码的特化；纯周期无固体的算例保持无分支版本。
                masked_ = has_solid_ || has_open_face_;
                if (cfg_.wall_force != nullptr)
                    std::fill_n(cfg_.wall_force,
                                static_cast<std::size_t>(1 + cfg_.force_zones) * record_size(),
                                real_t(0));

                const char *sgs_name = "None";
                if (cfg_.sgs == MomentGpuSgs::Smagorinsky)
                    sgs_name = "Smagorinsky";
                else if (cfg_.sgs == MomentGpuSgs::Wale)
                    sgs_name = "Wale";
                const char *coll_name = "BGK";
                if (cfg_.collision == MomentGpuCollision::CentralMoment)
                    coll_name = "CentralMoment";
                else if (cfg_.collision == MomentGpuCollision::Cumulant)
                    coll_name = "Cumulant";
                std::string label = "GPU moment q=" + std::to_string(cfg_.q) +
                                    " order=" + std::to_string(cfg_.reconstruction_order) +
                                    " collision=" + coll_name + " sgs=" + sgs_name;
                label_ = std::move(label);
            }

            ~MomentGpuEngineImpl() override
            {
                halo_.release();
                for (auto &entry : halo_nodes_cache_)
                {
                    if (entry.second)
                        cudaFree(entry.second);
                }
                halo_nodes_cache_.clear();
                if (h_halo_send_pinned_)
                    cudaFreeHost(h_halo_send_pinned_);
                if (h_halo_recv_pinned_)
                    cudaFreeHost(h_halo_recv_pinned_);
                if (diverge_event_)
                    cudaEventDestroy(diverge_event_);
                if (diverge_host_)
                    cudaFreeHost(diverge_host_);
                if (stream_)
                    cudaStreamDestroy(stream_);
                if (diverge_)
                    cudaFree(diverge_);
            }

            void upload_current() override
            {
                copy_h2d(host_.macro[parity_], macro_[parity_], cfg_.n_macro);
                copy_h2d(host_.pi[parity_], pi_[parity_], cfg_.n_pi);
                // 下一层也传一份：固体点两层都不会被代码写过，只有两层都和宿主一致，
                // 导出与 CPU 运行看到的才是同一份数据。
                copy_h2d(host_.macro[parity_ ^ 1], macro_[parity_ ^ 1], cfg_.n_macro);
                copy_h2d(host_.pi[parity_ ^ 1], pi_[parity_ ^ 1], cfg_.n_pi);
                uploaded_ = true;
            }

            void collide() override
            {
                if (has_force_field_)
                    refresh_force_field();
                const std::size_t blocks =
                    (static_cast<std::size_t>(cfg_.num_nodes) + kThreads - 1) / kThreads;
                dispatch_collide(static_cast<unsigned>(blocks));
            }

            void gather() override
            {
                run_gather_phase(/*tile_phase=*/0, /*run_post=*/true);
            }

            void gather_interior() override
            {
                run_gather_phase(/*tile_phase=*/1, /*run_post=*/false);
            }

            void gather_boundary() override
            {
                run_gather_phase(/*tile_phase=*/2, /*run_post=*/true);
            }

            void run_gather_phase(int tile_phase, bool run_post)
            {
                if (tile_phase != 2 && steps_in_stability_window_ == 0)
                    cuda_ok(cudaMemsetAsync(diverge_, 0, sizeof(int), stream_),
                            "diverge flag reset");
                // 块的划分必须和 TileShape 一致：3D 是 8×8×4，2D 是 32×8×1。
                const int tx = cfg_.dimension == 3 ? 8 : 32;
                const int ty = 8;
                const int tz = cfg_.dimension == 3 ? 4 : 1;
                const std::size_t global_x =
                    (static_cast<std::size_t>(cfg_.transform.nx) + tx - 1) / tx;
                const std::size_t global_y =
                    (static_cast<std::size_t>(cfg_.transform.ny) + ty - 1) / ty;
                const std::size_t global_z =
                    (static_cast<std::size_t>(cfg_.transform.nz) + tz - 1) / tz;
                dispatch_gather(static_cast<unsigned>(global_x), static_cast<unsigned>(global_y),
                                static_cast<unsigned>(global_z), tile_phase);

                if (!run_post)
                    return;

                // 壁面纠正必须排在 gather 之后：它读的是 gather 刚写完的下一层。同一
                // 条流上的顺序就是执行顺序。
                if (num_wall_links_ > 0)
                {
                    dispatch_wall();
                    dispatch_wall_force();
                }

                // 补丁排在壁面之后，对应宿主 ApplyBoundary 在 Stream 之后。
                if (num_patches_ > 0)
                    dispatch_patch();
            }

            void download_next() override
            {
                // Poll any completed prior async divergence readback without blocking.
                if (diverge_in_flight_ && diverge_event_ &&
                    cudaEventQuery(diverge_event_) == cudaSuccess)
                {
                    diverge_in_flight_ = false;
                    diverged_ = *diverge_host_;
                    if (diverged_ != 0)
                    {
                        copy_d2h(macro_[parity_ ^ 1], host_.macro[parity_ ^ 1], cfg_.n_macro);
                        copy_d2h(pi_[parity_ ^ 1], host_.pi[parity_ ^ 1], cfg_.n_pi);
                        return;
                    }
                }

                ++steps_in_stability_window_;
                const bool check_stability = steps_in_stability_window_ >= stability_interval_;
                const bool need_wall_force =
                    num_wall_links_ > 0 && cfg_.wall_force != nullptr && wall_totals_.bytes() > 0;

                if (!check_stability && !need_wall_force)
                    return;

                if (need_wall_force)
                {
                    cuda_ok(cudaStreamSynchronize(stream_), "gather sync");
                    wall_totals_.download(cfg_.wall_force);
                }

                if (!check_stability)
                    return;

                steps_in_stability_window_ = 0;
                if (diverge_in_flight_)
                {
                    cuda_ok(cudaEventSynchronize(diverge_event_), "diverge event sync");
                    diverge_in_flight_ = false;
                    diverged_ = *diverge_host_;
                    if (diverged_ != 0)
                    {
                        copy_d2h(macro_[parity_ ^ 1], host_.macro[parity_ ^ 1], cfg_.n_macro);
                        copy_d2h(pi_[parity_ ^ 1], host_.pi[parity_ ^ 1], cfg_.n_pi);
                        return;
                    }
                }

                cuda_ok(cudaMemcpyAsync(diverge_host_, diverge_, sizeof(int),
                                        cudaMemcpyDeviceToHost, stream_),
                        "diverge flag read");
                cuda_ok(cudaEventRecord(diverge_event_, stream_), "diverge event record");
                if (stability_interval_ > 1)
                {
                    diverge_in_flight_ = true;
                    return;
                }

                cuda_ok(cudaEventSynchronize(diverge_event_), "diverge event sync");
                const int flag = *diverge_host_;
                diverged_ = flag;

                if (flag != 0)
                {
                    // 发散：把含 NaN 的下一层整体回写，宿主的有限性检查会拒绝提交。
                    copy_d2h(macro_[parity_ ^ 1], host_.macro[parity_ ^ 1], cfg_.n_macro);
                    copy_d2h(pi_[parity_ ^ 1], host_.pi[parity_ ^ 1], cfg_.n_pi);
                }
            }

            void download_current() override
            {
                if (!uploaded_)
                    return; // 设备还没有被写入过，宿主才是权威
                cuda_ok(cudaStreamSynchronize(stream_), "sync before download");
                copy_d2h(macro_[parity_], host_.macro[parity_], cfg_.n_macro);
                copy_d2h(pi_[parity_], host_.pi[parity_], cfg_.n_pi);
            }

            void swap() override
            {
                parity_ ^= 1;
            }

            void set_parity(int parity) override
            {
                parity_ = parity != 0 ? 1 : 0;
            }

            void set_body_force(const std::array<real_t, 3> &force) override
            {
                cfg_.body_force = force;
            }

            bool set_force_field(const real_t *force_x, const real_t *force_y,
                                 const real_t *force_z, Index stride) override
            {
                if (force_x == nullptr || force_y == nullptr || force_z == nullptr ||
                    stride < cfg_.num_nodes)
                {
                    clear_force_field();
                    return force_x == nullptr;
                }
                if (force_stride_ != stride)
                {
                    for (int c = 0; c < 3; ++c)
                        force_buf_[c].reset(stride, 1);
                    force_stride_ = stride;
                }
                host_force_[0] = force_x;
                host_force_[1] = force_y;
                host_force_[2] = force_z;
                has_force_field_ = true;
                force_uploaded_ = false;
                return true;
            }

            void refresh_force_field() override
            {
                if (!has_force_field_)
                    return;
                for (int c = 0; c < 3; ++c)
                    cuda_ok(
                        cudaMemcpyAsync(force_buf_[c].data(), host_force_[c],
                                        static_cast<std::size_t>(force_stride_) * sizeof(real_t),
                                        cudaMemcpyHostToDevice, stream_),
                        "force field upload");
                force_uploaded_ = true;
            }

            void clear_force_field() override
            {
                has_force_field_ = false;
                force_uploaded_ = false;
                host_force_[0] = nullptr;
                host_force_[1] = nullptr;
                host_force_[2] = nullptr;
            }

            /// 移动壁速度。壁面可以在引擎挂上之后才注册，所以由宿主逐步提供；内容没
            /// 变就不重传，稳态每步只多一次向量比较。
            void set_zone_wall_velocity(const std::vector<std::array<real_t, 3>> &velocity) override
            {
                if (wall_zones_ <= 0 || zone_velocity_.bytes() == 0)
                    return;

                std::vector<real_t> flat(static_cast<std::size_t>(wall_zones_) * 3, real_t(0));
                const std::size_t n =
                    std::min(velocity.size(), static_cast<std::size_t>(wall_zones_));
                for (std::size_t z = 0; z < n; ++z)
                    for (int d = 0; d < 3; ++d)
                        flat[z * 3 + static_cast<std::size_t>(d)] = velocity[z][d];

                if (flat == zone_velocity_host_)
                    return;
                zone_velocity_host_ = flat;
                zone_velocity_.upload(flat.data(), stream_);
            }

            bool diverged() const override
            {
                return diverged_ != 0;
            }

            /// 非周期面补丁：内容不变就不重传（补丁只在注册边界时变一次）。
            void set_patches(const std::vector<MomentGpuPatch> &patches) override
            {
                if (patches == patch_host_)
                    return;
                patch_host_ = patches;

                std::vector<DevicePatchEntry> flat(patches.size());
                for (std::size_t k = 0; k < patches.size(); ++k)
                {
                    const MomentGpuPatch &p = patches[k];
                    DevicePatchEntry e;
                    e.node = p.node;
                    e.donor = p.donor;
                    e.kind = p.kind;
                    e.has_donor = p.has_donor ? 1 : 0;
                    e.rho = p.rho;
                    e.velocity[0] = p.velocity[0];
                    e.velocity[1] = p.velocity[1];
                    e.velocity[2] = p.velocity[2];
                    e.coefficient = p.coefficient;
                    flat[k] = e;
                }

                num_patches_ = static_cast<int>(flat.size());
                patch_entries_.reset(0);
                if (num_patches_ > 0)
                {
                    patch_entries_.reset(flat.size() * sizeof(DevicePatchEntry));
                    patch_entries_.upload(flat.data(), stream_);
                }
            }

            /// 从设备当前层的后碰撞状态打包 halo 载荷。宿主层在两次同步之间不
            /// 是权威，所以这里不能让调用方从宿主视图取数；节点表与载荷都经设备
            /// 暂存缓冲，内核跑在独立 halo 流上并等待计算流写完当前层。
            void pack_halo(const Index *nodes, Index count, real_t *buffer) override
            {
                if (count <= 0)
                    return;
                ensure_halo_values(count);
                halo_.record_compute_done(stream_);
                halo_.halo_wait_compute();
                const Index *d_nodes = cached_halo_nodes(nodes, count, halo_.stream());
                dispatch_halo_pack(d_nodes, count, static_cast<real_t *>(halo_values_.data()),
                                   halo_.stream());
                const std::size_t bytes = static_cast<std::size_t>(count) *
                                          static_cast<std::size_t>(cfg_.halo_payload) *
                                          sizeof(real_t);
                cuda_ok(cudaMemcpyAsync(h_halo_send_pinned_, halo_values_.data(), bytes,
                                        cudaMemcpyDeviceToHost, halo_.stream()),
                        "halo pack download");
                cuda_ok(cudaStreamSynchronize(halo_.stream()), "halo pack sync");
                std::memcpy(buffer, h_halo_send_pinned_, bytes);
            }

            /// 把收到的 halo 载荷写进 ghost 节点的当前层与内核缓存，并刷新三阶缓存。
            /// 解包在 halo 流上排队，计算流只等待事件，不在宿主侧阻塞整个计算流。
            void unpack_halo(const Index *nodes, Index count, const real_t *buffer) override
            {
                if (count <= 0)
                    return;
                ensure_halo_values(count);
                // 目标块的碰撞可能仍在计算流上运行并写 ghost 的松弛量；解包前必须
                // 等待它完成，否则解包结果会被随后结束的碰撞覆盖。
                halo_.record_compute_done(stream_);
                halo_.halo_wait_compute();
                const Index *d_nodes = cached_halo_nodes(nodes, count, halo_.stream());
                const std::size_t bytes = static_cast<std::size_t>(count) *
                                          static_cast<std::size_t>(cfg_.halo_payload) *
                                          sizeof(real_t);
                std::memcpy(h_halo_recv_pinned_, buffer, bytes);
                cuda_ok(cudaMemcpyAsync(halo_values_.data(), h_halo_recv_pinned_, bytes,
                                        cudaMemcpyHostToDevice, halo_.stream()),
                        "halo payload upload");
                dispatch_halo_unpack(d_nodes, count,
                                     static_cast<const real_t *>(halo_values_.data()),
                                     halo_.stream());
                cuda_ok(cudaStreamSynchronize(halo_.stream()), "halo unpack pinned sync");
                halo_.record_halo_done();
                halo_.compute_wait_halo(stream_);
            }

            bool supports_device_buffers() const override
            {
                return true;
            }

            void *allocate_device_buffer(std::size_t bytes) override
            {
                if (bytes == 0)
                    return nullptr;
                cuda_ok(cudaSetDevice(halo_.device_id()), "halo buffer device select");
                void *buffer = nullptr;
                cuda_ok(cudaMalloc(&buffer, bytes), "halo device buffer");
                return buffer;
            }

            void free_device_buffer(void *buffer) override
            {
                if (buffer == nullptr)
                    return;
                cuda_ok(cudaSetDevice(halo_.device_id()), "halo buffer device select");
                cuda_ok(cudaFree(buffer), "halo device buffer free");
            }

            void upload_device_bytes(void *device_destination, const void *host_source,
                                     std::size_t bytes) override
            {
                if (bytes == 0)
                    return;
                cuda_ok(cudaSetDevice(halo_.device_id()), "halo upload device select");
                cuda_ok(cudaMemcpyAsync(device_destination, host_source, bytes,
                                        cudaMemcpyHostToDevice, halo_.stream()),
                        "halo header upload");
            }

            void download_device_bytes(void *host_destination, const void *device_source,
                                       std::size_t bytes) override
            {
                if (bytes == 0)
                    return;
                cuda_ok(cudaSetDevice(halo_.device_id()), "halo download device select");
                cuda_ok(cudaMemcpyAsync(host_destination, device_source, bytes,
                                        cudaMemcpyDeviceToHost, halo_.stream()),
                        "halo header download");
            }

            void pack_block_halo_device(const Index *nodes, Index count,
                                        void *device_buffer) override
            {
                if (count <= 0)
                    return;
                halo_.record_compute_done(stream_);
                halo_.halo_wait_compute();
                const Index *d_nodes = cached_halo_nodes(nodes, count, halo_.stream());
                dispatch_halo_pack(d_nodes, count, static_cast<real_t *>(device_buffer),
                                   halo_.stream());
            }

            void unpack_block_halo_device(const Index *nodes, Index count,
                                          const void *device_buffer) override
            {
                if (count <= 0)
                    return;
                halo_.record_compute_done(stream_);
                halo_.halo_wait_compute();
                const Index *d_nodes = cached_halo_nodes(nodes, count, halo_.stream());
                dispatch_halo_unpack(d_nodes, count, static_cast<const real_t *>(device_buffer),
                                     halo_.stream());
                halo_.record_halo_done();
                halo_.compute_wait_halo(stream_);
            }

            void synchronize_halo_streams() override
            {
                cuda_ok(cudaStreamSynchronize(halo_.stream()), "halo stream sync");
            }

            const char *name() const override
            {
                return label_.c_str();
            }

          private:
            const Index *cached_halo_nodes(const Index *nodes, Index count, cudaStream_t stream)
            {
                const HaloNodesKey key{nodes, static_cast<std::size_t>(count)};
                auto it = halo_nodes_cache_.find(key);
                if (it != halo_nodes_cache_.end())
                    return it->second;

                Index *d_ptr = nullptr;
                const std::size_t node_bytes = static_cast<std::size_t>(count) * sizeof(Index);
                cuda_ok(cudaMalloc(reinterpret_cast<void **>(&d_ptr), node_bytes),
                        "halo nodes cache alloc");
                cuda_ok(cudaMemcpyAsync(d_ptr, nodes, node_bytes, cudaMemcpyHostToDevice, stream),
                        "halo nodes cache upload");
                halo_nodes_cache_.emplace(key, d_ptr);
                return d_ptr;
            }

            void ensure_halo_values(Index count)
            {
                if (cfg_.halo_payload <= 0)
                    throw std::logic_error("moment gpu: halo payload layout is missing");
                const std::size_t value_bytes = static_cast<std::size_t>(count) *
                                                static_cast<std::size_t>(cfg_.halo_payload) *
                                                sizeof(real_t);
                if (halo_values_.bytes() < value_bytes)
                    halo_values_.reset(value_bytes);
                if (halo_pinned_bytes_ < value_bytes)
                {
                    if (h_halo_send_pinned_)
                        cudaFreeHost(h_halo_send_pinned_);
                    if (h_halo_recv_pinned_)
                        cudaFreeHost(h_halo_recv_pinned_);
                    h_halo_send_pinned_ = nullptr;
                    h_halo_recv_pinned_ = nullptr;
                    cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&h_halo_send_pinned_),
                                          value_bytes, cudaHostAllocDefault),
                            "allocate moment pinned halo send buffer");
                    cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&h_halo_recv_pinned_),
                                          value_bytes, cudaHostAllocDefault),
                            "allocate moment pinned halo recv buffer");
                    halo_pinned_bytes_ = value_bytes;
                }
            }

            void copy_h2d(const real_t *src, DeviceBuffer &dst, int comps)
            {
                const std::size_t bytes = static_cast<std::size_t>(comps) *
                                          static_cast<std::size_t>(cfg_.stride) * sizeof(real_t);
                cuda_ok(cudaMemcpyAsync(dst.data(), src, bytes, cudaMemcpyHostToDevice, stream_),
                        "upload");
            }

            void copy_d2h(const DeviceBuffer &src, real_t *dst, int comps)
            {
                const std::size_t bytes = static_cast<std::size_t>(comps) *
                                          static_cast<std::size_t>(cfg_.stride) * sizeof(real_t);
                cuda_ok(cudaMemcpyAsync(dst, src.data(), bytes, cudaMemcpyDeviceToHost, stream_),
                        "download");
                cuda_ok(cudaStreamSynchronize(stream_), "download sync");
            }

            const real_t *force_field_x() const
            {
                return has_force_field_ && force_uploaded_ ? force_buf_[0].data() : nullptr;
            }
            const real_t *force_field_y() const
            {
                return has_force_field_ && force_uploaded_ ? force_buf_[1].data() : nullptr;
            }
            const real_t *force_field_z() const
            {
                return has_force_field_ && force_uploaded_ ? force_buf_[2].data() : nullptr;
            }

            template <class Lattice, MomentGpuCollision KIND, MomentGpuSgs SGS, bool ORDER3,
                      bool HAS_SOLID>
            void launch_collide_one(unsigned blocks)
            {
                const real_t force_x = cfg_.body_force[0];
                const real_t force_y = cfg_.body_force[1];
                const real_t force_z = cfg_.body_force[2];
                const auto *solid = static_cast<const std::uint8_t *>(solid_.data());
                moment_collide_kernel<Lattice, KIND, SGS, ORDER3, HAS_SOLID>
                    <<<blocks, kThreads, 0, stream_>>>(
                        macro_[parity_].data(), pi_[parity_].data(), pi_post_.data(), omega_.data(),
                        t3_.data(), solid, cfg_.num_nodes, cfg_.stride, cfg_.omega,
                        cfg_.smagorinsky_cs, cfg_.wale_cw, force_x, force_y, force_z,
                        force_field_x(), force_field_y(), force_field_z());
                cuda_ok(cudaGetLastError(), "collide launch");
            }

            template <class Lattice, bool ORDER3, bool HAS_SOLID>
            void launch_collide(unsigned blocks)
            {
                // 碰撞规则与亚格子模型各自选择内核特化；None 的实例在编译期去掉
                // 全部 SGS 分支，保持无模型路径的代码形态。
                const auto launch_for = [&](auto tag)
                {
                    constexpr MomentGpuSgs SGS = decltype(tag)::value;
                    if (cfg_.collision == MomentGpuCollision::Bgk)
                        launch_collide_one<Lattice, MomentGpuCollision::Bgk, SGS, ORDER3,
                                           HAS_SOLID>(blocks);
                    else if (cfg_.collision == MomentGpuCollision::CentralMoment)
                        launch_collide_one<Lattice, MomentGpuCollision::CentralMoment, SGS, ORDER3,
                                           HAS_SOLID>(blocks);
                    else
                        launch_collide_one<Lattice, MomentGpuCollision::Cumulant, SGS, ORDER3,
                                           HAS_SOLID>(blocks);
                };
                switch (cfg_.sgs)
                {
                case MomentGpuSgs::None:
                    launch_for(std::integral_constant<MomentGpuSgs, MomentGpuSgs::None>{});
                    break;
                case MomentGpuSgs::Smagorinsky:
                    launch_for(std::integral_constant<MomentGpuSgs, MomentGpuSgs::Smagorinsky>{});
                    break;
                case MomentGpuSgs::Wale:
                    launch_for(std::integral_constant<MomentGpuSgs, MomentGpuSgs::Wale>{});
                    break;
                default:
                    throw std::invalid_argument(
                        "moment gpu: unsupported SGS model for the collide kernel");
                }
            }

            template <class Lattice> void launch_collide(unsigned blocks)
            {
                const bool order3 = cfg_.reconstruction_order >= 3;
                if (has_solid_)
                {
                    if (order3)
                        launch_collide<Lattice, true, true>(blocks);
                    else
                        launch_collide<Lattice, false, true>(blocks);
                }
                else
                {
                    if (order3)
                        launch_collide<Lattice, true, false>(blocks);
                    else
                        launch_collide<Lattice, false, false>(blocks);
                }
            }

            template <class Lattice, bool ORDER3, bool MASKED>
            void launch_gather(unsigned global_x, unsigned global_y, unsigned global_z,
                               int tile_phase)
            {
                using tile = TileShape<Lattice::D>;
                constexpr int threads = tile::THREADS;
                const std::size_t shared_bytes =
                    static_cast<std::size_t>(tile::NMACRO + Lattice::D * (Lattice::D + 1) / 2) *
                    tile::SH * sizeof(real_t);

                moment_gather_tile_kernel<Lattice, ORDER3, MASKED>
                    <<<dim3(global_x, global_y, global_z), threads, shared_bytes, stream_>>>(
                        macro_[parity_ ^ 1].data(), pi_[parity_ ^ 1].data(), macro_[parity_].data(),
                        pi_post_.data(), t3_.data(),
                        static_cast<const std::uint8_t *>(solid_.data()),
                        owned_.bytes() > 0 ? static_cast<const std::uint8_t *>(owned_.data())
                                           : nullptr,
                        cfg_.transform, cfg_.stride, cfg_.body_force[0], cfg_.body_force[1],
                        cfg_.body_force[2], diverge_, tile_phase, force_field_x(), force_field_y(),
                        force_field_z());
                cuda_ok(cudaGetLastError(), "gather launch");
            }

            template <class Lattice, bool ORDER3>
            void launch_gather(unsigned global_x, unsigned global_y, unsigned global_z,
                               int tile_phase)
            {
                if (masked_)
                    launch_gather<Lattice, ORDER3, true>(global_x, global_y, global_z, tile_phase);
                else
                    launch_gather<Lattice, ORDER3, false>(global_x, global_y, global_z, tile_phase);
            }

            template <class Lattice>
            void launch_halo_pack(const Index *d_nodes, Index count, real_t *out,
                                  cudaStream_t stream)
            {
                const unsigned blocks = static_cast<unsigned>(
                    (static_cast<std::size_t>(count) + kThreads - 1) / kThreads);
                moment_halo_pack_kernel<Lattice><<<blocks, kThreads, 0, stream>>>(
                    macro_[parity_].data(), pi_post_.data(), omega_.data(),
                    static_cast<const std::uint8_t *>(solid_.data()), d_nodes, count, cfg_.stride,
                    cfg_.halo_payload, cfg_.omega, out);
                cuda_ok(cudaGetLastError(), "halo pack launch");
            }

            void dispatch_halo_pack(const Index *d_nodes, Index count, real_t *out,
                                    cudaStream_t stream)
            {
                switch (cfg_.q)
                {
                case 9:
                    launch_halo_pack<core::lattice::D2Q9>(d_nodes, count, out, stream);
                    return;
                case 19:
                    launch_halo_pack<core::lattice::D3Q19>(d_nodes, count, out, stream);
                    return;
                case 27:
                    launch_halo_pack<core::lattice::D3Q27>(d_nodes, count, out, stream);
                    return;
                default:
                    throw std::invalid_argument("moment gpu: unsupported lattice");
                }
            }

            template <class Lattice, bool ORDER3>
            void launch_halo_unpack(const Index *d_nodes, Index count, const real_t *in,
                                    cudaStream_t stream)
            {
                const unsigned blocks = static_cast<unsigned>(
                    (static_cast<std::size_t>(count) + kThreads - 1) / kThreads);
                moment_halo_unpack_kernel<Lattice, ORDER3><<<blocks, kThreads, 0, stream>>>(
                    in, d_nodes, count, cfg_.stride, cfg_.halo_payload, macro_[parity_].data(),
                    pi_post_.data(), omega_.data(), t3_.data(), cfg_.body_force[0],
                    cfg_.body_force[1], cfg_.body_force[2], force_field_x(), force_field_y(),
                    force_field_z());
                cuda_ok(cudaGetLastError(), "halo unpack launch");
            }

            template <class Lattice>
            void launch_halo_unpack(const Index *d_nodes, Index count, const real_t *in,
                                    cudaStream_t stream)
            {
                if (cfg_.reconstruction_order >= 3)
                    launch_halo_unpack<Lattice, true>(d_nodes, count, in, stream);
                else
                    launch_halo_unpack<Lattice, false>(d_nodes, count, in, stream);
            }

            void dispatch_halo_unpack(const Index *d_nodes, Index count, const real_t *in,
                                      cudaStream_t stream)
            {
                switch (cfg_.q)
                {
                case 9:
                    launch_halo_unpack<core::lattice::D2Q9>(d_nodes, count, in, stream);
                    return;
                case 19:
                    launch_halo_unpack<core::lattice::D3Q19>(d_nodes, count, in, stream);
                    return;
                case 27:
                    launch_halo_unpack<core::lattice::D3Q27>(d_nodes, count, in, stream);
                    return;
                default:
                    throw std::invalid_argument("moment gpu: unsupported lattice");
                }
            }

            /// 壁面力一条记录的分量数，必须与 WallForceSink::record_size() 一致。
            std::size_t record_size() const
            {
                return static_cast<std::size_t>(3 * cfg_.dimension + 3);
            }

            template <class Lattice, bool ORDER3> void launch_wall()
            {
                const int blocks = (wall_nodes_ + kThreads - 1) / kThreads;
                moment_cut_link_wall_kernel<Lattice, ORDER3><<<blocks, kThreads, 0, stream_>>>(
                    macro_[parity_].data(), pi_post_.data(), macro_[parity_ ^ 1].data(),
                    pi_[parity_ ^ 1].data(), static_cast<const std::uint8_t *>(solid_.data()),
                    static_cast<const DeviceWallLink *>(wall_links_.data()),
                    static_cast<const Index *>(wall_nodes_data_.data()),
                    static_cast<const int *>(wall_offsets_.data()), wall_nodes_,
                    static_cast<const real_t *>(zone_velocity_.data()), wall_zones_, cfg_.transform,
                    cfg_.stride, cfg_.body_force[0], cfg_.body_force[1], cfg_.body_force[2],
                    static_cast<real_t *>(wall_records_.data()), num_wall_links_, diverge_,
                    force_field_x(), force_field_y(), force_field_z());
                cuda_ok(cudaGetLastError(), "cut link wall launch");
            }

            template <int D> void launch_wall_force()
            {
                moment_wall_force_reduce_kernel<D><<<1, kThreads, 0, stream_>>>(
                    static_cast<const real_t *>(wall_records_.data()),
                    static_cast<const int *>(wall_zone_of_.data()), num_wall_links_, wall_zones_,
                    static_cast<real_t *>(wall_totals_.data()));
                cuda_ok(cudaGetLastError(), "wall force reduce launch");
            }

            void dispatch_collide(unsigned blocks)
            {
                switch (cfg_.q)
                {
                case 9:
                    launch_collide<core::lattice::D2Q9>(blocks);
                    return;
                case 19:
                    launch_collide<core::lattice::D3Q19>(blocks);
                    return;
                case 27:
                    launch_collide<core::lattice::D3Q27>(blocks);
                    return;
                default:
                    throw std::invalid_argument("moment gpu: unsupported lattice");
                }
            }

            void dispatch_gather(unsigned global_x, unsigned global_y, unsigned global_z,
                                 int tile_phase)
            {
                const bool order3 = cfg_.reconstruction_order >= 3;
                switch (cfg_.q)
                {
                case 9:
                    if (order3)
                        launch_gather<core::lattice::D2Q9, true>(global_x, global_y, global_z,
                                                                 tile_phase);
                    else
                        launch_gather<core::lattice::D2Q9, false>(global_x, global_y, global_z,
                                                                  tile_phase);
                    return;
                case 19:
                    if (order3)
                        launch_gather<core::lattice::D3Q19, true>(global_x, global_y, global_z,
                                                                  tile_phase);
                    else
                        launch_gather<core::lattice::D3Q19, false>(global_x, global_y, global_z,
                                                                   tile_phase);
                    return;
                case 27:
                    if (order3)
                        launch_gather<core::lattice::D3Q27, true>(global_x, global_y, global_z,
                                                                  tile_phase);
                    else
                        launch_gather<core::lattice::D3Q27, false>(global_x, global_y, global_z,
                                                                   tile_phase);
                    return;
                default:
                    throw std::invalid_argument("moment gpu: unsupported lattice");
                }
            }

            void dispatch_wall()
            {
                const bool order3 = cfg_.reconstruction_order >= 3;
                switch (cfg_.q)
                {
                case 9:
                    if (order3)
                        launch_wall<core::lattice::D2Q9, true>();
                    else
                        launch_wall<core::lattice::D2Q9, false>();
                    return;
                case 19:
                    if (order3)
                        launch_wall<core::lattice::D3Q19, true>();
                    else
                        launch_wall<core::lattice::D3Q19, false>();
                    return;
                case 27:
                    if (order3)
                        launch_wall<core::lattice::D3Q27, true>();
                    else
                        launch_wall<core::lattice::D3Q27, false>();
                    return;
                default:
                    throw std::invalid_argument("moment gpu: unsupported lattice");
                }
            }

            void dispatch_wall_force()
            {
                if (cfg_.dimension == 2)
                    launch_wall_force<2>();
                else
                    launch_wall_force<3>();
            }

            /// 补丁内核不依赖重建阶数，只按 lattice 选出方向数。
            void dispatch_patch()
            {
                const int blocks = (num_patches_ + kThreads - 1) / kThreads;
                switch (cfg_.q)
                {
                case 9:
                    launch_patch<core::lattice::D2Q9>(blocks);
                    return;
                case 19:
                    launch_patch<core::lattice::D3Q19>(blocks);
                    return;
                case 27:
                    launch_patch<core::lattice::D3Q27>(blocks);
                    return;
                default:
                    throw std::invalid_argument("moment gpu: unsupported lattice");
                }
            }

            template <class Lattice> void launch_patch(int blocks)
            {
                moment_patch_kernel<Lattice><<<blocks, kThreads, 0, stream_>>>(
                    macro_[parity_].data(), pi_[parity_].data(), macro_[parity_ ^ 1].data(),
                    pi_[parity_ ^ 1].data(),
                    static_cast<const DevicePatchEntry *>(patch_entries_.data()), num_patches_,
                    cfg_.stride);
                cuda_ok(cudaGetLastError(), "patch launch");
            }

            /// CPU 的 owns_node：坐标落在非周期面（0 或 extent-1）上的节点由边界条件
            /// 负责，内核不写它，壁面也不在它上面作用。
            bool owns_node(Index n) const
            {
                if (cfg_.owned != nullptr)
                    return cfg_.owned[n] != 0;
                const domain::BlockTransform &transform = cfg_.transform;
                Index rem = n;
                for (int d = 0; d < cfg_.dimension; ++d)
                {
                    const int extent = transform.extent(d);
                    const int halo = transform.halo(d);
                    const int p = static_cast<int>(rem % static_cast<Index>(extent));
                    rem /= static_cast<Index>(extent);
                    if (p < halo || p >= extent - halo)
                        return false;
                    if (!transform.periodic(d))
                    {
                        const int axis_origin =
                            d == 0 ? transform.origin_x
                                   : (d == 1 ? transform.origin_y : transform.origin_z);
                        const int global_position = axis_origin + p - halo;
                        if (global_position == 0 ||
                            global_position == transform.global_extent(d) - 1)
                            return false;
                    }
                }
                return true;
            }

            /// 宿主侧整理 cut link：丢掉目标点是固体、或在非周期面上的 link（CPU 侧
            /// 同一条 owns_node 判据），按目标点分组、组内保持原表顺序，再整块拷到设备。
            void build_wall_links()
            {
                if (cfg_.links == nullptr || cfg_.num_links == 0)
                    return;

                std::vector<int> valid;
                valid.reserve(cfg_.num_links);
                int zones = 0;
                for (std::size_t j = 0; j < cfg_.num_links; ++j)
                {
                    const core::SurfaceData &link = cfg_.links[j];
                    if (cfg_.solid != nullptr && cfg_.solid[link.fluid_idx])
                        continue;
                    if (!owns_node(link.fluid_idx))
                        continue;
                    valid.push_back(static_cast<int>(j));
                    if (link.zone_id >= 0)
                        zones = std::max(zones, static_cast<int>(link.zone_id) + 1);
                }
                if (valid.empty())
                    return;

                std::vector<DeviceWallLink> links(valid.size());
                std::vector<int> zone_of(valid.size());
                for (std::size_t k = 0; k < valid.size(); ++k)
                {
                    const core::SurfaceData &link = cfg_.links[static_cast<std::size_t>(valid[k])];
                    DeviceWallLink out;
                    out.target = link.fluid_idx;
                    out.record = static_cast<int>(k);
                    out.direction = link.direction;
                    out.zone = link.zone_id;
                    out.q = link.q;
                    links[k] = out;
                    zone_of[k] = link.zone_id;
                }

                // 组内保持原顺序：同一目标点的多条 link 由同一个线程按这个次序作用，
                // 加法顺序与 CPU 的 link 遍历完全一致。
                std::stable_sort(links.begin(), links.end(),
                                 [](const DeviceWallLink &a, const DeviceWallLink &b)
                                 { return a.target < b.target; });

                std::vector<Index> nodes;
                std::vector<int> offsets;
                nodes.reserve(links.size());
                offsets.reserve(links.size() + 1);
                for (std::size_t k = 0; k < links.size(); ++k)
                {
                    if (k == 0 || links[k].target != links[k - 1].target)
                    {
                        nodes.push_back(links[k].target);
                        offsets.push_back(static_cast<int>(k));
                    }
                }
                offsets.push_back(static_cast<int>(links.size()));

                wall_nodes_ = static_cast<int>(nodes.size());
                num_wall_links_ = static_cast<int>(links.size());
                wall_zones_ = std::min(zones, cfg_.force_zones);

                const std::size_t n = static_cast<std::size_t>(num_wall_links_);
                wall_links_.reset(n * sizeof(DeviceWallLink));
                wall_links_.upload(links.data(), stream_);
                wall_nodes_data_.reset(nodes.size() * sizeof(Index));
                wall_nodes_data_.upload(nodes.data(), stream_);
                wall_offsets_.reset(offsets.size() * sizeof(int));
                wall_offsets_.upload(offsets.data(), stream_);
                wall_zone_of_.reset(n * sizeof(int));
                wall_zone_of_.upload(zone_of.data(), stream_);

                wall_records_.reset(n * record_size() * sizeof(real_t));
                wall_totals_.reset(static_cast<std::size_t>(1 + wall_zones_) * record_size() *
                                   sizeof(real_t));
                if (wall_zones_ > 0)
                {
                    zone_velocity_host_.assign(static_cast<std::size_t>(wall_zones_) * 3,
                                               real_t(0));
                    zone_velocity_.reset(static_cast<std::size_t>(wall_zones_) * 3 *
                                         sizeof(real_t));
                    zone_velocity_.upload(zone_velocity_host_.data(), stream_);
                }
            }

            MomentGpuConfig cfg_;
            MomentGpuHostLayers host_;
            DeviceBuffer macro_[2];
            DeviceBuffer pi_[2];
            DeviceBuffer pi_post_;
            DeviceBuffer omega_;
            DeviceBuffer t3_;
            DeviceRaw solid_;
            DeviceRaw owned_;
            struct HaloNodesKey
            {
                const Index *data = nullptr;
                std::size_t size = 0;

                bool operator==(const HaloNodesKey &other) const noexcept
                {
                    return data == other.data && size == other.size;
                }
            };

            struct HaloNodesKeyHash
            {
                std::size_t operator()(const HaloNodesKey &key) const noexcept
                {
                    std::size_t h = std::hash<const void *>{}(key.data);
                    h ^= std::hash<std::size_t>{}(key.size) + 0x9e3779b97f4a7c15ULL + (h << 6) +
                         (h >> 2);
                    return h;
                }
            };

            DeviceBuffer force_buf_[3];
            const real_t *host_force_[3] = {nullptr, nullptr, nullptr};
            Index force_stride_ = 0;
            bool has_force_field_ = false;
            bool force_uploaded_ = false;
            std::unordered_map<HaloNodesKey, Index *, HaloNodesKeyHash> halo_nodes_cache_;
            DeviceRaw halo_values_;
            real_t *h_halo_send_pinned_ = nullptr;
            real_t *h_halo_recv_pinned_ = nullptr;
            std::size_t halo_pinned_bytes_ = 0;
            DeviceRaw wall_links_;
            DeviceRaw wall_nodes_data_;
            DeviceRaw wall_offsets_;
            DeviceRaw wall_zone_of_;
            DeviceRaw wall_records_;
            DeviceRaw wall_totals_;
            DeviceRaw zone_velocity_;
            std::vector<real_t> zone_velocity_host_;
            DeviceRaw patch_entries_;
            /// 最近一次 set_patches 的内容，用来跳过重复上传。
            std::vector<MomentGpuPatch> patch_host_;
            int num_patches_ = 0;
            int wall_nodes_ = 0;
            int num_wall_links_ = 0;
            int wall_zones_ = 0;
            /// 域内是否有非周期面。有面时 gather 的 halo 需要判越界，走带掩码的特化。
            bool has_open_face_ = false;
            /// has_solid_ || has_open_face_：gather 的 shared 掩码特化开关。
            bool masked_ = false;
            /// 域内是否有固体点。没有时 collide 走不带掩码的特化，周期算例的
            /// 吞吐不受带壁支持影响。
            bool has_solid_ = false;
            int *diverge_ = nullptr;
            int *diverge_host_ = nullptr;
            cudaEvent_t diverge_event_ = nullptr;
            core::Index stability_interval_ = 1;
            core::Index steps_in_stability_window_ = 0;
            bool diverge_in_flight_ = false;
            cudaStream_t stream_ = nullptr;
            communication::GpuHaloStream halo_;
            int parity_ = 0;
            bool uploaded_ = false;
            int diverged_ = 0;
            std::string label_;
        };

    } // namespace

    std::unique_ptr<MomentGpuEngine> make_moment_gpu_engine(const MomentGpuConfig &config,
                                                            const MomentGpuHostLayers &layers,
                                                            std::string &error)
    {
        error.clear();

        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0)
        {
            error = "Execution.Backend: no CUDA device is available; choose CpuSerial "
                    "or CpuOmp";
            return nullptr;
        }
        // 一个 rank 固定落在一张卡上：同一 rank 的多个块共用一张设备，不同
        // rank 按模设备数错开，避免多进程争用同一张卡。
        const int rank = communication::MpiGuard::instance().rank();
        const int device = ((rank % devices) + devices) % devices;
        const cudaError_t device_status = cudaSetDevice(device);
        if (device_status != cudaSuccess)
        {
            error = std::string("Execution.Backend: cannot select CUDA device ") +
                    std::to_string(device) + ": " + cudaGetErrorString(device_status);
            return nullptr;
        }

        try
        {
            return std::make_unique<MomentGpuEngineImpl>(config, layers);
        }
        catch (const std::exception &e)
        {
            error = e.what();
            return nullptr;
        }
    }

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
