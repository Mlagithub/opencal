#pragma once
// ============================================================================
//  gpu_dynamics.hpp — IDeviceSyncable + Device-side dynamics parameter PODs
// ============================================================================
//
//  Placed in backend/ so that the core interfaces stay CUDA-free.
//  Each collision model's device-side parameters are defined as POD structs
//  that can be uploaded to device memory and read by GPU kernels.

#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstdint>

// CUDA 头必须出现在 namespace 之前：放进 namespace 会把 CUDA 的声明关进
// 命名空间里，host 侧 ::cudaXxx 全部变成未声明（C2039）。
#ifdef OPENCAL_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace opencal::backend
{

    // ============================================================================
    //  IDeviceSyncable — opt-in interface for models needing device-param sync
    // ============================================================================
    //
    //  Collision models whose parameters can change at runtime (body force, G,
    //  gravity, Cs, etc.) implement this interface.  GpuCollisionSweep checks
    //  it once per time step (via a cached pointer), avoiding per-step
    //  dynamic_cast overhead.
    //
    //  This interface lives in backend/ — core/ is never aware of it.

    class IDeviceSyncable
    {
      public:
        /// Returns true if any device-side parameter has changed since last sync.
        virtual bool device_params_dirty() const = 0;

        /// Clears the dirty flag after parameters have been uploaded.
        virtual void clear_device_params_dirty() = 0;

        virtual ~IDeviceSyncable() = default;
    };

    // ============================================================================
    //  Device-parameter PODs (one per collision model)
    // ============================================================================

    /// BGK / SRT device parameters.
    struct DeviceBgkParams
    {
        core::real_t omega;
        core::real_t tau;
        core::Vector<core::real_t, 3> body_force;
    };

    /// TRT device parameters.
    /// omega_plus / omega_minus are the relaxation frequencies (lambda is used
    /// on the host to compute omega_minus from omega_plus; the kernel only needs
    /// the resulting frequencies).
    struct DeviceTrtParams
    {
        core::real_t omega_plus;
        core::real_t omega_minus;
        core::Vector<core::real_t, 3> body_force;
    };

    /// MRT device parameters.
    /// s[] are the relaxation rates, computed on the host from omega.
    /// The M transform matrix itself is constexpr (MomentTransform<L>) — no upload needed.
    struct DeviceMrtParams
    {
        core::real_t s[27]; // max Q=27; only first Lattice::Q elements are used
        core::Vector<core::real_t, 3> body_force;
    };

    /// Cumulant device parameters.
    /// Reference: Geier et al. (2015) — 2nd-order cumulants for the stress tensor,
    /// plus 3rd/4th-order rates.  omega_nu is the primary shear viscosity rate.
    struct DeviceCumulantParams
    {
        core::real_t omega_nu;   // shear viscosity rate
        core::real_t omega_bulk; // bulk viscosity rate (default 1.19)
        core::real_t omega_3;    // 3rd-order cumulant rate (default 1.0)
        core::real_t omega_4;    // 4th-order cumulant rate (default 1.0)
        core::Vector<core::real_t, 3> body_force;
    };

    /// Regularized device parameters.
    struct DeviceRegularizedParams
    {
        core::real_t omega;
    };

    /// Pseudopotential (Shan-Chen) device parameters.
    /// Wraps the base BGK params and adds multiphase-specific fields.
    struct DevicePseudopotentialParams
    {
        DeviceBgkParams bgk;
        core::real_t G;
        core::real_t wall_psi;
        core::real_t gravity;
        int gravity_dir;
        core::Index force_stride = 0; // padded stride for d_force (0 defaults to node_count)
    };

    /// SGS Smagorinsky device parameters.
    struct DeviceSmagorinskyParams
    {
        core::real_t Cs;         // Smagorinsky constant (τ0 = 3ν0 + 0.5 is baked into base omega)
        core::real_t base_omega; // base relaxation frequency for ν0
        core::real_t base_tau;
    };

    /// SGS WALE device parameters.
    struct DeviceWaleParams
    {
        core::real_t Cw;
        core::real_t base_omega;
        core::real_t base_tau;
    };

    // ============================================================================
    //  Boundary device-parameter PODs
    // ============================================================================

    /// VelocityInlet (Equilibrium) device parameters.
    struct DeviceEquilibriumInletParams
    {
        core::real_t u[3]; // target velocity
        core::real_t rho;  // target density (default 1.0)
    };

    /// ConvectiveOutflow device parameters.
    struct DeviceConvectiveOutflowParams
    {
        core::Index interior_offset; // signed offset from outlet to interior neighbour
    };

    /// Pressure (Anti-Bounce-Back) device parameters.
    struct DeviceAntiBounceBackParams
    {
        core::real_t rho; // target density
    };

    /// VelocityInlet (NEE) device parameters.
    struct DeviceNeeInletParams
    {
        core::real_t u[3];            // target velocity
        core::Index nx;               // block extent X
        core::Index ny;               // block extent Y
        core::Index nz;               // block extent Z
        core::LatticeIndex direction; // unit step from inlet to interior fluid cell
        bool per_x;
        bool per_y;
        bool per_z;
        int ramp_steps = 0; // cosine ramp steps matching CPU nee.hpp
    };

    /// ZeroGradientOutlet device parameters.  The donor cell sits one node inside
    /// the domain along the face normal, so the kernel needs the grid extents to
    /// turn a flat index back into coordinates.
    struct DeviceZeroGradientParams
    {
        core::Index nx;
        core::Index ny;
        core::LatticeIndex direction;
    };

    // ============================================================================
    //  upload helpers (cold path — called during compile())
    // ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

    template <typename Params>
    Params *upload_device_params(const Params &host_params, cudaStream_t stream = 0)
    {
        Params *d_params = nullptr;
        cudaMalloc(&d_params, sizeof(Params));
        cudaMemcpyAsync(d_params, &host_params, sizeof(Params), cudaMemcpyHostToDevice, stream);
        return d_params;
    }

#endif // OPENCAL_ENABLE_CUDA

} // namespace opencal::backend
