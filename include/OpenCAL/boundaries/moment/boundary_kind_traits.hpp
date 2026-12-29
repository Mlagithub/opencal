#pragma once
// 边界种类行为特征与注册表：投影器只通过特征查询读取供体策略与校验策略，
// 新增边界种类向统一注册表登记特征即可，不需要修改几何或投影核心。

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/flag_field.hpp>

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace opencal::boundaries::moment
{
    /// 投影校验策略需要的上下文：块几何、供体固体标记、节点标志与边界规格。
    struct BoundaryValidationContext
    {
        const domain::BlockGeometry *geometry = nullptr;
        const std::vector<std::uint8_t> *solid = nullptr;
        const domain::FlagField *flags = nullptr;
        const BoundarySpec *spec = nullptr;
        const std::string *zone_name = nullptr;
        const std::string *boundary_name = nullptr;
    };

    /// 投影校验策略返回非空错误信息表示该边界投影非法。
    using BoundaryValidationStrategy = std::string (*)(const BoundaryValidationContext &);

    struct BoundaryKindTraits
    {
        bool reads_donor = false;
        BoundaryValidationStrategy validate = nullptr;
    };

    /// PressureOutlet 的投影校验策略：入口/出口只能落在流固或流体节点上，
    /// 供体与节点标志必须自洽。
    inline std::string validate_pressure_outlet_patch(const BoundaryValidationContext &context)
    {
        ASSERT_ENSURE(context.zone_name != nullptr && context.boundary_name != nullptr &&
                          context.spec != nullptr && context.geometry != nullptr &&
                          context.solid != nullptr,
                      ConfigValidationFailed, "BoundaryKindTraits",
                      "PressureOutlet validation requires zone, boundary, spec, geometry and "
                      "solid context");
        const auto is_non_wall_patch_flag = [](NodeFlag flag)
        {
            switch (flag)
            {
            case NodeFlag::INLET_VELOCITY:
            case NodeFlag::INLET_PRESSURE:
            case NodeFlag::OUTLET:
            case NodeFlag::SYMMETRY:
                return true;
            default:
                return false;
            }
        };
        const auto &zone_name = *context.zone_name;
        const auto &boundary_name = *context.boundary_name;
        const BoundarySpec &spec = *context.spec;
        const domain::BlockGeometry &geometry = *context.geometry;
        const domain::BlockDomain &block = geometry.block();
        const std::vector<std::uint8_t> &solid = *context.solid;

        if (!(spec.rho > core::real_t(0)))
            return "zone '" + zone_name + "' PressureOutlet requires a positive density target";

        std::vector<core::Index> patch_nodes;
        patch_nodes.reserve(spec.patch.size());
        for (const boundaries::PatchNode &p : spec.patch)
            patch_nodes.push_back(p.node);
        std::sort(patch_nodes.begin(), patch_nodes.end());

        const std::string prefix = "zone '" + zone_name + "' (" + boundary_name + ") block " +
                                   std::to_string(block.block_id()) + ": PressureOutlet ";
        for (const boundaries::PatchNode &p : spec.patch)
        {
            if (!p.has_donor)
                return "zone '" + zone_name + "' (" + boundary_name + ") block " +
                       std::to_string(block.block_id()) + ": PressureOutlet node " +
                       std::to_string(p.node) +
                       " has no donor; set wall_axis and wall_dir so the donor "
                       "lies inside the domain";

            const core::Index donor = p.donor;
            const core::Index memory_nodes =
                static_cast<core::Index>(geometry.memory_box().volume());
            if (donor >= solid.size() || donor >= memory_nodes)
                return prefix + "donor " + std::to_string(donor) +
                       " lies outside the block interior";

            const core::LatticeIndex memory_cell = geometry.from_memory_index(donor);
            if (!geometry.contains_inner_memory(memory_cell))
                return prefix + "donor " + std::to_string(donor) +
                       " lies outside the block interior";

            if (solid[donor] != 0)
                return prefix + "donor " + std::to_string(donor) + " is a solid node";

            if (std::binary_search(patch_nodes.begin(), patch_nodes.end(), donor))
                return prefix + "donor " + std::to_string(donor) +
                       " is also a PressureOutlet patch node; a multi-layer "
                       "outlet would read a value written in the same pass";

            if (context.flags != nullptr && context.flags->get_flag(donor) != NodeFlag::FLUID &&
                is_non_wall_patch_flag(context.flags->get_flag(donor)))
                return prefix + "donor " + std::to_string(donor) +
                       " is another non-wall boundary patch node; a boundary "
                       "condition would write it in the same pass";
        }
        return {};
    }

    /// 内置边界种类是否读取供体，由共享约束描述符唯一决定。注册表只保存该
    /// 种类专属的校验策略，内置行不再各写一份布尔值。
    inline bool builtin_reads_donor(BoundaryKind kind)
    {
        return boundary_constraint_descriptor(boundary_constraint_kind(kind)).reads_donor;
    }

    using MomentBoundaryTraitsRegistry = core::Registry<BoundaryKind, BoundaryKindTraits>;

    inline MomentBoundaryTraitsRegistry &moment_boundary_traits_registry()
    {
        return MomentBoundaryTraitsRegistry::instance();
    }

    /// 内置边界种类通过静态自注册登记到统一注册表。覆盖整个状态或只约束壁面
    /// 通量的种类不读取供体，也要登记，使投影器对任意 BoundaryKind 都能回答
    /// “是否需要校验供体”，不必在调用点另列白名单。
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::VelocityInlet,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::VelocityInlet),
                                               nullptr}),
                           moment_traits_velocity_inlet);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::NeeVelocityInlet,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::NeeVelocityInlet),
                                               nullptr}),
                           moment_traits_nee_velocity_inlet);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::Periodic,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::Periodic),
                                               nullptr}),
                           moment_traits_periodic);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::BounceBack,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::BounceBack),
                                               nullptr}),
                           moment_traits_bounce_back);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::MovingWall,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::MovingWall),
                                               nullptr}),
                           moment_traits_moving_wall);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::CurvedWall,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::CurvedWall),
                                               nullptr}),
                           moment_traits_curved_wall);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::ZeroGradientOutlet,
                           (BoundaryKindTraits{
                               builtin_reads_donor(BoundaryKind::ZeroGradientOutlet), nullptr}),
                           moment_traits_zero_gradient);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::ConvectiveOutlet,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::ConvectiveOutlet),
                                               nullptr}),
                           moment_traits_convective);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::PressureOutlet,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::PressureOutlet),
                                               &validate_pressure_outlet_patch}),
                           moment_traits_pressure_outlet);
    OPENCAL_REGISTER_VALUE(moment_boundary_traits_registry(), BoundaryKind::Symmetry,
                           (BoundaryKindTraits{builtin_reads_donor(BoundaryKind::Symmetry),
                                               nullptr}),
                           moment_traits_symmetry);

    /// 运行时注册自定义边界种类特征的唯一入口；表构造时从注册表生成快照。
    inline void register_moment_boundary_traits(BoundaryKind kind, BoundaryKindTraits traits)
    {
        moment_boundary_traits_registry().replace_value(kind, traits);
    }

    class BoundaryKindTraitsTable
    {
      public:
        BoundaryKindTraitsTable()
        {
            reload();
        }

        void reload()
        {
            traits_.clear();
            const auto &registry = moment_boundary_traits_registry();
            for (const BoundaryKind kind : registry.keys())
                traits_.emplace(kind, registry.try_create(kind));
        }

        BoundaryKindTraits traits(BoundaryKind kind) const
        {
            const auto it = traits_.find(kind);
            ASSERT_ENSURE(it != traits_.end(), ConfigValidationFailed, "BoundaryKindTraits",
                          "boundary kind " + std::to_string(static_cast<int>(kind)) +
                              " has no registered traits");
            return it->second;
        }

        bool reads_donor(BoundaryKind kind) const
        {
            return traits(kind).reads_donor;
        }

      private:
        std::map<BoundaryKind, BoundaryKindTraits> traits_;
    };

    inline BoundaryKindTraitsTable make_builtin_moment_boundary_traits()
    {
        return BoundaryKindTraitsTable{};
    }
} // namespace opencal::boundaries::moment
