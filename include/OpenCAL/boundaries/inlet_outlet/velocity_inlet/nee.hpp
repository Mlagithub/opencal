#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <vector>
#include <span>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

namespace opencal::boundaries::inlet_outlet::velocity_inlet {

/**
 * @brief Non-Equilibrium Extrapolation (NEE) velocity inlet boundary.
 *
 * Reconstructs unknown populations at the inlet as:
 *   f_i = f_i^eq(ρ_adj, u_target) + (f_i^neq)_adj
 *
 * where (f_i^neq)_adj is the non-equilibrium part from the adjacent
 * interior fluid node.  This is more accurate and stable than simple
 * equilibrium assignment.
 *
 * Reference: Zhao-Li Guo et al. (2002), "Non-equilibrium extrapolation
 * method for velocity and pressure boundary conditions in the lattice
 * Boltzmann method", Chinese Physics, 11(4):366.
 *
 * @tparam Lattice  Lattice descriptor.
 */
template <typename Lattice>
class NeeVelocityInlet : public core::IBoundaryProcessor {
public:
    /**
     * @param pdfs       Distribution field.
     * @param macro      Macroscopic field.
     * @param flag_field Flag field (to find adjacent fluid nodes).
     * @param indices    Inlet node indices.
     * @param u_target   Target velocity (lattice units).
     * @param Nx,Ny,Nz   Grid dimensions.
     * @param wall_dir   Direction from inlet to interior (+1 or -1 along an axis).
     * @param wall_axis  Axis of the inlet face: 0=x, 1=y, 2=z.
     */
    NeeVelocityInlet(domain::PdfField<Lattice>& pdfs,
                     domain::MacroField& macro,
                     const domain::FlagField& flag_field,
                     std::span<const core::Index> indices,
                     const core::Vector<core::real_t, Lattice::D>& u_target,
                     core::Index Nx, core::Index Ny, core::Index Nz,
                     int wall_dir, int wall_axis)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          u_target_(u_target), Nx_(Nx), Ny_(Ny), Nz_(Nz),
          wall_dir_(wall_dir), wall_axis_(wall_axis)
    {}

    void apply(int parity) override {
        // Precompute the "gather" direction to reach the adjacent interior node.
        // From the inlet node, the interior is one step in wall_dir along wall_axis.
        int interior_dir = -1;
        for (int d = 0; d < Lattice::Q; ++d) {
            if constexpr (Lattice::D == 2) {
                if (wall_axis_ == 0 && Lattice::cx[d] == wall_dir_ && Lattice::cy[d] == 0)
                    { interior_dir = d; break; }
                if (wall_axis_ == 1 && Lattice::cy[d] == wall_dir_ && Lattice::cx[d] == 0)
                    { interior_dir = d; break; }
            } else {
                if (wall_axis_ == 0 && Lattice::cx[d] == wall_dir_
                    && Lattice::cy[d] == 0 && Lattice::cz[d] == 0)
                    { interior_dir = d; break; }
                if (wall_axis_ == 1 && Lattice::cy[d] == wall_dir_
                    && Lattice::cx[d] == 0 && Lattice::cz[d] == 0)
                    { interior_dir = d; break; }
                if (wall_axis_ == 2 && Lattice::cz[d] == wall_dir_
                    && Lattice::cx[d] == 0 && Lattice::cy[d] == 0)
                    { interior_dir = d; break; }
            }
        }

        for (core::Index idx : indices_) {
            // Find adjacent interior fluid node
            auto opt_adj = domain::neighbor_index<Lattice>(
                idx, interior_dir, Nx_, Ny_, Nz_);
            if (!opt_adj) continue;

            core::Index adj = *opt_adj;
            if (flag_field_.get_flag(adj) != core::NodeFlag::FLUID) continue;

            // Read density from adjacent node (velocity is enforced)
            core::real_t rho_adj = macro_.rho(adj);
            core::real_t rho = rho_adj;

            // NEE: f_i(inlet) = f_i^eq(rho, u_target) + (f_i(adj) - f_i^eq(adj))
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t feq_boundary = dynamics::compute_feq<Lattice>(i, rho, u_target_);

                auto u_adj = macro_.template velocity<Lattice::D>(adj);
                core::real_t feq_adj = dynamics::compute_feq<Lattice>(i, rho_adj, u_adj);
                core::real_t f_adj = pdfs_.f(adj, i, parity);
                core::real_t f_neq = f_adj - feq_adj;

                pdfs_.f(idx, i, parity) = feq_boundary + f_neq;
            }

            // Store macroscopic state at the inlet
            macro_.rho(idx) = rho;
            macro_.template set_velocity<Lattice::D>(idx, u_target_);
        }
    }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IBoundaryProcessor,
            domain::PdfField<Lattice>&, domain::MacroField&, const domain::FlagField&,
            std::span<const core::Index>, const preprocessing::ZoneDescriptor&,
            core::Index, core::Index, core::Index
        >::instance().regist("VelocityInlet", [](auto& p, auto& m, auto& ff, auto idx, auto& zd, auto Nx, auto Ny, auto Nz) {
            core::Vector<core::real_t, Lattice::D> bc_vel{};
            for (int d = 0; d < Lattice::D && d < 3; ++d) {
                bc_vel[d] = static_cast<core::real_t>(zd.velocity[d]);
            }
            return std::make_unique<NeeVelocityInlet>(p, m, ff, idx, bc_vel, Nx, Ny, Nz, zd.wall_dir, zd.wall_axis);
        });
    }();

private:
    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::Vector<core::real_t, Lattice::D> u_target_;
    core::Index Nx_, Ny_, Nz_;
    int wall_dir_;
    int wall_axis_;
};

} // namespace opencal::boundaries::inlet_outlet::velocity_inlet
