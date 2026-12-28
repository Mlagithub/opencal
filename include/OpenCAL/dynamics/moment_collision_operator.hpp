#pragma once
// ============================================================================
//  moment_collision_operator.hpp — moment collision adapter and registry
// ============================================================================
//
//  The collision variants are plain value policies (moment::BgkCollision,
//  moment::CentralMomentCollision, moment::CumulantCollision).  This header
//  provides the single adapter that exposes a policy through the generic
//  ICollisionOperator interface, mirroring PdfCollisionOperator on the
//  distribution side, plus the registry that maps a configuration name to an
//  adapter.  No collision rule inherits from another.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/collision/moment/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/moment/central_moment_collision.hpp>
#include <OpenCAL/dynamics/collision/moment/cumulant_collision.hpp>
#include <OpenCAL/dynamics/material_property.hpp>
#include <OpenCAL/interfaces/ICollisionOperator.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal::dynamics
{

    /// Batch inputs shared by every moment collision policy.  The kernel owns the
    /// scratch the gather stage reads back, so the operator receives it per call.
    ///
    /// The relaxed Pi is stored component major: component c of node n sits at
    /// `pi_post[c * pi_stride + n]`.  A node's own entries are therefore strided,
    /// but every consumer sweeps nodes in storage order, and the gather stage
    /// reads one whole component of a batch as a single vector load.
    template <int D, class MacroT, class PiT> struct MomentCollisionContext
    {
        core::real_t *pi_post = nullptr;   ///< MomentLayout::n_pi rows of pi_stride
        core::Index pi_stride = 0;         ///< distance between two components
        core::real_t *omega_eff = nullptr; ///< one relaxed rate per node
        BackendKind backend = BackendKind::CpuSerial;
        /// 按材质编号解析的物性表；为空表示使用常数松弛率。
        const MaterialPropertyTable *material_properties = nullptr;
        const std::int16_t *material_ids = nullptr;
    };

    /// Adapter from a moment collision policy to the generic collision interface.
    /// The virtual call happens once per batch; the node loop stays inside the
    /// policy and keeps its compile-time branch structure.
    template <class Lattice, class MacroT, class PiT, class SgsModel, class Policy>
    class MomentCollisionOperator final
        : public core::ICollisionOperator<
              opencal::representation::moment::MomentView<Lattice::D, MacroT, PiT>,
              MomentCollisionContext<Lattice::D, MacroT, PiT>>
    {
      public:
        static constexpr int dim = Lattice::D;
        using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
        using context_t = MomentCollisionContext<dim, MacroT, PiT>;

        MomentCollisionOperator(core::real_t omega, SgsModel sgs,
                                core::span<const std::uint8_t> solid)
            : policy_(omega, std::move(sgs), solid)
        {
        }

        void relax(view_t view, core::span<const core::Index> /*nodes*/,
                   const context_t &context) override
        {
            policy_.prepare(view, context.pi_post, context.pi_stride, context.omega_eff,
                            context.backend, context.material_properties, context.material_ids);
        }

        const char *name() const
        {
            return Policy::name();
        }

      private:
        Policy policy_;
    };

    /// Types shared by the moment collision registry.
    template <class Lattice, class MacroT, class PiT, class SgsModel, bool HasSgs>
    struct MomentCollisionTypes
    {
        static constexpr int dim = Lattice::D;
        using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
        using context_t = MomentCollisionContext<dim, MacroT, PiT>;
        using operator_t = core::ICollisionOperator<view_t, context_t>;
        using registry_t = core::Registry<std::string, std::unique_ptr<operator_t>, core::real_t,
                                          SgsModel, core::span<const std::uint8_t>>;
    };

    /// One independent registry per template instantiation.  Selection is
    /// cold-path; the hot loop keeps the concrete operator type.
    template <class Lattice, class MacroT, class PiT, class SgsModel, bool HasSgs>
    const typename MomentCollisionTypes<Lattice, MacroT, PiT, SgsModel, HasSgs>::registry_t &
    moment_collision_registry()
    {
        using types = MomentCollisionTypes<Lattice, MacroT, PiT, SgsModel, HasSgs>;
        using registry_t = typename types::registry_t;

        static const bool initialized = []
        {
            auto &reg = registry_t::instance();

            if constexpr (rule_supports(RepresentationKind::Moment, lattice_tag_of<Lattice>, "BGK"))
            {
                reg.regist(
                    "BGK",
                    [](core::real_t omega, SgsModel sgs, core::span<const std::uint8_t> solid)
                    {
                        return std::make_unique<MomentCollisionOperator<
                            Lattice, MacroT, PiT, SgsModel,
                            moment::BgkCollision<Lattice, MacroT, PiT, SgsModel, HasSgs>>>(
                            omega, std::move(sgs), solid);
                    });
            }

            if constexpr (rule_supports(RepresentationKind::Moment, lattice_tag_of<Lattice>,
                                        "CentralMoment"))
            {
                reg.regist(
                    "CentralMoment",
                    [](core::real_t omega, SgsModel sgs, core::span<const std::uint8_t> solid)
                    {
                        return std::make_unique<
                            MomentCollisionOperator<Lattice, MacroT, PiT, SgsModel,
                                                    moment::CentralMomentCollision<
                                                        Lattice, MacroT, PiT, SgsModel, HasSgs>>>(
                            omega, std::move(sgs), solid);
                    });
            }

            if constexpr (rule_supports(RepresentationKind::Moment, lattice_tag_of<Lattice>,
                                        "Cumulant"))
            {
                reg.regist(
                    "Cumulant",
                    [](core::real_t omega, SgsModel sgs, core::span<const std::uint8_t> solid)
                    {
                        return std::make_unique<MomentCollisionOperator<
                            Lattice, MacroT, PiT, SgsModel,
                            moment::CumulantCollision<Lattice, MacroT, PiT, SgsModel, HasSgs>>>(
                            omega, std::move(sgs), solid);
                    });
            }

            return true;
        }();
        (void)initialized;
        return registry_t::instance();
    }

    /// Select a moment collision by configuration name.  The caller validates the
    /// name against the capability table first, so an unknown or unavailable rule
    /// here is an internal error and throws instead of silently falling back.
    template <class Lattice, class MacroT, class PiT, class SgsModel, bool HasSgs>
    std::unique_ptr<
        typename MomentCollisionTypes<Lattice, MacroT, PiT, SgsModel, HasSgs>::operator_t>
    make_moment_collision(const std::string &name, core::real_t omega, SgsModel sgs,
                          core::span<const std::uint8_t> solid)
    {
        return moment_collision_registry<Lattice, MacroT, PiT, SgsModel, HasSgs>().create(
            name, omega, std::move(sgs), solid);
    }

} // namespace opencal::dynamics
