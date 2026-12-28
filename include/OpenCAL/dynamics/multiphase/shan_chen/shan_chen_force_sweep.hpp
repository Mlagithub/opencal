#pragma once
// ============================================================================
//  shan_chen_force_sweep.hpp — Shan-Chen interaction force (Phase A)
// ============================================================================
//
//  The pseudopotential force is a full-domain source term: every fluid node
//  reads its neighbours before collision.  Keeping it as an ISweep lets the
//  scheduler run it in Phase A while the distribution keeps its ordinary
//  collide-and-stream dynamics.
//
//    F(x,t) = −G · ψ(x,t) · Σ_i w_i · ψ(x + c_i·Δt, t) · c_i
//
//  Wall wetting is controlled via wall_psi (pseudopotential assigned to solid
//  nodes).  Gravity is added here so it survives the scheduler's
//  ForceView::clear() at the start of the phase.

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace opencal::dynamics::multiphase
{

    /**
     * @brief Writes the Shan-Chen interaction force and gravity to a ForceView.
     *
     * @tparam Lattice  Fluid lattice descriptor (D2Q9, D3Q19, D3Q27).
     * @tparam EOS      Equation of state (ShanChenEOS, CarnahanStarlingEOS, ...).
     */
    template <typename Lattice, typename EOS> class ShanChenForceSweep final : public core::ISweep
    {
      public:
        ShanChenForceSweep(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                           const opencal::representation::pdf::MacroView &macro,
                           const domain::FlagField &flag_field, domain::ForceView &force,
                           const EOS &eos, core::real_t G, core::real_t wall_psi,
                           core::real_t gravity, int gravity_dir,
                           core::span<const core::Index> indices)
            : pdfs_(pdfs), macro_(macro), flag_field_(flag_field), force_(force), eos_(eos), G_(G),
              wall_psi_(wall_psi), gravity_(gravity), gravity_dir_(gravity_dir),
              indices_(indices.begin(), indices.end())
        {
        }

        void execute(int /*current_parity*/, core::Index /*step*/) override
        {
            constexpr int Q = Lattice::Q;
            constexpr int D = Lattice::D;
            const core::Index N = macro_.num_nodes();

            // Step 0: Compute ψ(ρ) for ALL nodes (fluid + solid).
            // Solid nodes get wall_psi, which controls wetting.
            psi_.resize(N);
            for (core::Index idx = 0; idx < N; ++idx)
            {
                if (flag_field_.get_flag(idx) == NodeFlag::FLUID)
                {
                    psi_[idx] = compute_psi(macro_.rho(idx));
                }
                else
                {
                    psi_[idx] = wall_psi_;
                }
            }

            // Step 1: Compute interaction force for the requested fluid nodes.
            const domain::GridGeometry geometry(pdfs_.nx(), pdfs_.ny(), pdfs_.nz(), pdfs_.per_x(),
                                                pdfs_.per_y(), pdfs_.per_z());
            for (core::Index idx : indices_)
            {
                core::real_t psi_x = psi_[idx];
                if (psi_x <= 0.0)
                    continue;

                core::Vector<core::real_t, D> F{};

                for (int i = 0; i < Q; ++i)
                {
                    bool is_rest = true;
                    for (int d = 0; d < D; ++d)
                        if (Lattice::c[i][d] != 0)
                        {
                            is_rest = false;
                            break;
                        }
                    if (is_rest)
                        continue;

                    auto opt_nb = geometry.neighbor_index<Lattice>(idx, i);

                    core::real_t psi_nb = 0.0;
                    if (opt_nb)
                    {
                        psi_nb = psi_[*opt_nb];
                    }

                    core::real_t coeff = G_ * psi_x * Lattice::w[i] * psi_nb;
                    for (int d = 0; d < D; ++d)
                        F[d] -= coeff * static_cast<core::real_t>(Lattice::c[i][d]);
                }

                // Step 2: Gravity survives the scheduler's ForceView::clear().
                if (gravity_dir_ >= 0 && gravity_dir_ < D)
                    F[gravity_dir_] += gravity_;

                // Step 3: Force clipping for Guo-scheme stability.
                // Guo requires |F| * tau / rho < c_s; clip to a safe margin.
                core::real_t F_sq = 0;
                for (int d = 0; d < D; ++d)
                    F_sq += F[d] * F[d];
                core::real_t F_mag = std::sqrt(F_sq);
                core::real_t rho_x = macro_.rho(idx);
                if (rho_x < core::real_t(1e-6))
                    rho_x = core::real_t(1e-6);
                core::real_t F_max = core::real_t(0.15) * rho_x;
                if (F_mag > F_max)
                {
                    core::real_t scale = F_max / F_mag;
                    for (int d = 0; d < D; ++d)
                        F[d] *= scale;
                }

                core::Vector<core::real_t, 3> F3;
                F3[0] = static_cast<core::real_t>(F[0]);
                F3[1] = static_cast<core::real_t>(F[1]);
                F3[2] = (D >= 3) ? static_cast<core::real_t>(F[2]) : core::real_t{0};
                force_.set_force(idx, F3);
            }
        }

      private:
        core::real_t compute_psi(core::real_t rho) const
        {
            if constexpr (requires { eos_.psi(rho, G_); })
            {
                return eos_.psi(rho, G_);
            }
            else
            {
                return eos_.psi(rho);
            }
        }

        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        const opencal::representation::pdf::MacroView &macro_;
        const domain::FlagField &flag_field_;
        domain::ForceView &force_;
        EOS eos_;
        core::real_t G_;
        core::real_t wall_psi_;
        core::real_t gravity_;
        int gravity_dir_;
        std::vector<core::Index> indices_;
        std::vector<core::real_t> psi_;
    };

} // namespace opencal::dynamics::multiphase
