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
        using MaskSdfFn = std::function<core::real_t(core::real_t x, core::real_t y, core::real_t z)>;
        using GpuDispatchFn =
            std::function<void(LagrangianMarkerCloud &cloud,
                               const domain::DynamicCellMask *mask,
                               const domain::CellTransitionReport *transitions,
                               const core::StepContext &context)>;

        IbmSweep(LagrangianMarkerCloud &cloud, int dimension, core::Index nx, core::Index ny,
                 core::Index nz, const core::real_t *rho, core::real_t *ux, core::real_t *uy,
                 core::real_t *uz, core::real_t *fx, core::real_t *fy, core::real_t *fz,
                 core::real_t dt = core::real_t(1), int iterations = 3)
            : cloud_(&cloud), dimension_(dimension), nx_(nx), ny_(ny), nz_(nz), rho_(rho),
              ux_(ux), uy_(uy), uz_(uz), fx_(fx), fy_(fy), fz_(fz), dt_(dt),
              iterations_(iterations)
        {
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
                const core::LatticeBox box{
                    {0, 0, 0},
                    {static_cast<int>(nx_), static_cast<int>(ny_),
                     dimension_ >= 3 ? static_cast<int>(nz_) : 1}};
                transitions = mask_->update_aabb(box, solid_predicate_);
                trans_ptr = &transitions;
            }

            if (gpu_dispatch_)
            {
                gpu_dispatch_(*cloud_, mask_, trans_ptr, context);
            }
            else if (rho_ != nullptr && ux_ != nullptr && uy_ != nullptr && fx_ != nullptr &&
                     fy_ != nullptr)
            {
                apply_multi_direct_forcing(*cloud_, dimension_, nx_, ny_, nz_, rho_, ux_, uy_, uz_,
                                           fx_, fy_, fz_, dt_, iterations_);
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
        LagrangianMarkerCloud *cloud_ = nullptr;
        int dimension_ = 2;
        core::Index nx_ = 0;
        core::Index ny_ = 0;
        core::Index nz_ = 1;
        const core::real_t *rho_ = nullptr;
        core::real_t *ux_ = nullptr;
        core::real_t *uy_ = nullptr;
        core::real_t *uz_ = nullptr;
        core::real_t *fx_ = nullptr;
        core::real_t *fy_ = nullptr;
        core::real_t *fz_ = nullptr;
        core::real_t dt_ = core::real_t(1);
        int iterations_ = 3;
        domain::DynamicCellMask *mask_ = nullptr;
        MaskSdfFn solid_predicate_;
        KinematicsFn kinematics_fn_;
        GpuDispatchFn gpu_dispatch_;
        std::array<core::real_t, 3> last_center_{};
        Wrench last_wrench_{};
    };

} // namespace opencal::dynamics::ibm
