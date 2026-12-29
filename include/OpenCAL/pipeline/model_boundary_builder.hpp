#pragma once
// ============================================================================
//  model_boundary_builder.hpp — typed boundaries for auxiliary blocks
// ============================================================================
//
//  A model declares the boundaries it needs as typed values
//  (`MaterialTemperatureWallSpec`, `PhaseFieldWettingSpec`).  This builder owns
//  construction: it resolves the block, collects the solid nodes once, and
//  dispatches on the block's lattice into the scheme's post-collision stage.
//
//  The set of boundary kinds is closed, so `std::visit` over
//  `ScalarBoundarySpec` is exhaustive and type-checked; there is no string
//  kind and no untyped payload.
//
//  Representation note: the concrete sweeps write PDF populations, so this
//  builder currently implements the PDF representation only.  A moment model
//  that declares auxiliary-block boundaries will need its own installer over
//  the moment projection context, not a reuse of these PDF sweeps.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/physics/model_definition.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <vector>

namespace opencal
{
    class ISweepHost;
}

namespace opencal::pipeline
{

    class ModelBoundaryBuilder
    {
      public:
        /// 每条声明都只描述一个块上的边界；调用方按本地块逐个构造，
        /// `sweep_host` 是方案注册扫部的统一入口。
        explicit ModelBoundaryBuilder(SimulationAssembly::BlockState &block,
                                      ISweepHost &sweep_host);

        /// Apply one declared boundary.  Missing blocks or an empty solid set make
        /// the boundary a no-op.
        void add(const ScalarBoundarySpec &spec);

        void add_all(const std::vector<ScalarBoundarySpec> &specs);

      private:
        void add_material_temperature_wall(const MaterialTemperatureWallSpec &spec);
        void add_phasefield_wetting(const PhaseFieldWettingSpec &spec);

        SimulationAssembly::BlockState &block_;
        ISweepHost &sweep_host_;
        /// Collected once at construction; every declared boundary shares it.
        std::vector<core::Index> solid_nodes_;
    };

} // namespace opencal::pipeline
