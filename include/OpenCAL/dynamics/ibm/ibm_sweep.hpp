#pragma once
// ============================================================================
//  ibm_sweep.hpp — Representation-agnostic ISweep wrapper for IBM / FSI
// ============================================================================
//
//  Connects `DynamicCellMask`, `LagrangianMarkerCloud`, and Multi-Direct
//  Forcing (CPU default or optional GPU dispatch callback) into the standard
//  `SweepScheduler` phase pipeline for both PDF and Moment solvers.

#include <OpenCAL/core/step_context.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/dynamic_cell_mask.hpp>
#include <OpenCAL/dynamics/ibm/multi_direct_forcing.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>

#include <array>
#include <functional>
#include <memory>
#include <utility>

namespace opencal::dynamics::ibm
{

    /// Optional rigid-body kinematics callback evaluated at the start of each step.
    struct RigidBodyKinematics
    {
        std::array<core::real_t, 3> center{};
        std::array<core::real_t, 3> linear_velocity{};
        std::array<core::real_t, 3> angular_velocity{};
    };

    /// Sweep implementing Multi-Direct Forcing IBM (and optional Moving IBB
    /// fresh-node transition tracking) as a standard `core::ISweep`.
    class IbmSweep final : public core::ISweep
    {
      public:
        using KinematicsFn = std::function<RigidBodyKinematics(std::uint64_t step)>;
        using MaskSdfFn =
            std::function<core::real_t(core::real_t x, core::real_t y, core::real_t z)>;
        using GpuDispatchFn = std::function<void(
            LagrangianMarkerCloud &cloud, const domain::DynamicCellMask *mask,
            const domain::CellTransitionReport *transitions, const core::StepContext &context)>;

        /// 本步要插值/修正的宏观场指针（rho 只读，u 可写）。
        ///
        /// 双缓冲表示（Moment）每步 Swap 后当前层会换到另一块缓冲，因此指针
        /// 不能只在挂载时绑定一次；解析器在每次 execute() 开头重新取当前层。
        struct MacroPointers
        {
            const core::real_t *rho = nullptr;
            core::real_t *ux = nullptr;
            core::real_t *uy = nullptr;
            core::real_t *uz = nullptr;
        };
        using MacroPointerResolver = std::function<MacroPointers()>;

        IbmSweep(LagrangianMarkerCloud &cloud, int dimension, core::Index nx, core::Index ny,
                 core::Index nz, const core::real_t *rho, core::real_t *ux, core::real_t *uy,
                 core::real_t *uz, core::real_t *force_x, core::real_t *force_y,
                 core::real_t *force_z, core::real_t dt = core::real_t(1), int iterations = 3)
            : cloud_(&cloud), dimension_(dimension), nx_(nx), ny_(ny), nz_(nz), rho_(rho), ux_(ux),
              uy_(uy), uz_(uz), force_x_(force_x), force_y_(force_y), force_z_(force_z), dt_(dt),
              iterations_(iterations)
        {
        }

        /// Owning variant: keeps the marker cloud alive for the sweep's lifetime.
        IbmSweep(std::shared_ptr<LagrangianMarkerCloud> cloud, int dimension, core::Index nx,
                 core::Index ny, core::Index nz, const core::real_t *rho, core::real_t *ux,
                 core::real_t *uy, core::real_t *uz, core::real_t *force_x, core::real_t *force_y,
                 core::real_t *force_z, core::real_t dt = core::real_t(1), int iterations = 3)
            : cloud_owner_(std::move(cloud)), cloud_(cloud_owner_.get()), dimension_(dimension),
              nx_(nx), ny_(ny), nz_(nz), rho_(rho), ux_(ux), uy_(uy), uz_(uz), force_x_(force_x),
              force_y_(force_y), force_z_(force_z), dt_(dt), iterations_(iterations)
        {
        }

        LagrangianMarkerCloud &cloud() noexcept
        {
            return *cloud_;
        }
        const LagrangianMarkerCloud &cloud() const noexcept
        {
            return *cloud_;
        }

        void set_kinematics(KinematicsFn fn)
        {
            kinematics_fn_ = std::move(fn);
        }

        void set_dynamic_mask(domain::DynamicCellMask *mask, MaskSdfFn solid_predicate)
        {
            mask_ = mask;
            solid_predicate_ = std::move(solid_predicate);
        }

        void set_gpu_dispatch(GpuDispatchFn fn)
        {
            gpu_dispatch_ = std::move(fn);
        }

        /// 每步执行前重新解析宏观场指针（双缓冲层切换后仍指向当前层）。
        void set_macro_pointer_resolver(MacroPointerResolver fn)
        {
            macro_resolver_ = std::move(fn);
        }

        void execute(const core::StepContext &context) override
        {
            if (cloud_ == nullptr)
                return;

            RigidBodyKinematics kin{};
            if (kinematics_fn_)
            {
                kin = kinematics_fn_(context.step);
                last_center_ = kin.center;
                cloud_->update_rigid_body(kin.center, kin.linear_velocity, kin.angular_velocity);
            }

            domain::CellTransitionReport transitions{};
            const domain::CellTransitionReport *trans_ptr = nullptr;
            if (mask_ != nullptr && solid_predicate_)
            {
                const core::LatticeBox box{{0, 0, 0},
                                           {static_cast<int>(nx_), static_cast<int>(ny_),
                                            dimension_ >= 3 ? static_cast<int>(nz_) : 1}};
                transitions = mask_->update_aabb(box, solid_predicate_);
                trans_ptr = &transitions;
            }

            if (gpu_dispatch_)
            {
                gpu_dispatch_(*cloud_, mask_, trans_ptr, context);
            }
            else
            {
                const core::real_t *rho = rho_;
                core::real_t *ux = ux_;
                core::real_t *uy = uy_;
                core::real_t *uz = uz_;
                if (macro_resolver_)
                {
                    const MacroPointers resolved = macro_resolver_();
                    rho = resolved.rho;
                    ux = resolved.ux;
                    uy = resolved.uy;
                    uz = resolved.uz;
                }
                if (rho != nullptr && ux != nullptr && uy != nullptr && force_x_ != nullptr &&
                    force_y_ != nullptr)
                {
                    apply_multi_direct_forcing(*cloud_, dimension_, nx_, ny_, nz_, rho, ux, uy, uz,
                                               force_x_, force_y_, force_z_, dt_, iterations_);
                }
            }

            last_wrench_ = cloud_->integrate_fluid_wrench(last_center_);
        }

        const Wrench &last_wrench() const noexcept
        {
            return last_wrench_;
        }

        void set_body_center(const std::array<core::real_t, 3> &center) noexcept
        {
            last_center_ = center;
        }

      private:
        std::shared_ptr<LagrangianMarkerCloud> cloud_owner_;
        LagrangianMarkerCloud *cloud_ = nullptr;
        int dimension_ = 2;
        core::Index nx_ = 0;
        core::Index ny_ = 0;
        core::Index nz_ = 1;
        const core::real_t *rho_ = nullptr;
        core::real_t *ux_ = nullptr;
        core::real_t *uy_ = nullptr;
        core::real_t *uz_ = nullptr;
        core::real_t *force_x_ = nullptr;
        core::real_t *force_y_ = nullptr;
        core::real_t *force_z_ = nullptr;
        core::real_t dt_ = core::real_t(1);
        int iterations_ = 3;
        domain::DynamicCellMask *mask_ = nullptr;
        MaskSdfFn solid_predicate_;
        KinematicsFn kinematics_fn_;
        GpuDispatchFn gpu_dispatch_;
        MacroPointerResolver macro_resolver_;
        std::array<core::real_t, 3> last_center_{};
        Wrench last_wrench_{};
    };

} // namespace opencal::dynamics::ibm
