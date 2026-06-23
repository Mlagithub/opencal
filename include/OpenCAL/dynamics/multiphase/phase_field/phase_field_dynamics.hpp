#pragma once

#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/collision/bgk_collision.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential_source.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/block.hpp>
#include <optional>

namespace opencal::dynamics::phase_field {

template <typename SL>
class PhaseFieldDynamics : public core::IDynamics {
public:
    using CollisionType = AddSource<BgkCollision<SL>, ChemicalPotentialSource<SL>, SL>;

    PhaseFieldDynamics(domain::PdfView<SL>& g_pdfs,
                       domain::ScalarView& order_parameter,
                       domain::ForceView& force_field,
                       const domain::MacroView& fluid_macro,
                       core::real_t omega_phi,
                       core::real_t M)
        : g_pdfs_(g_pdfs)
        , order_parameter_(order_parameter)
        , force_field_(&force_field)
        , fluid_macro_(fluid_macro)
        , collision_(omega_phi, ChemicalPotentialSource<SL>{M})
    {}

    void collide_and_stream_batch(
        core::span<const core::Index> indices, int current_parity) override
    {
        constexpr int Q = SL::Q;
        constexpr int D = SL::D;
        int next_parity = 1 - current_parity;

        const core::Index Nx = g_pdfs_.nx();
        const core::Index Ny = g_pdfs_.ny();
        const core::Index Nz = g_pdfs_.nz();
        const bool px = g_pdfs_.per_x(), py = g_pdfs_.per_y(), pz = g_pdfs_.per_z();

        for (core::Index idx : indices) {
            // ── GATHER ──
            core::real_t g_in[Q];
            for (int i = 0; i < Q; ++i) {
                auto opt_nei = domain::BlockDomain::neighbor_static<SL>(
                    idx, i, Nx, Ny, Nz, px, py, pz);
                if (opt_nei) {
                    g_in[i] = g_pdfs_.f(*opt_nei, SL::opp[i], current_parity);
                } else {
                    g_in[i] = 0;  // out-of-domain: zero (should not happen for fluid nodes)
                }
            }

            // ── Macroscopic: φ = Σ g_i ──
            core::real_t phi = 0;
            for (int i = 0; i < Q; ++i) phi += g_in[i];
            order_parameter_(idx) = phi;

            // Get fluid velocity for Allen-Cahn LBE advection
            core::real_t u[D] = {};
            u[0] = fluid_macro_.ux(idx);
            if constexpr (D >= 2) u[1] = fluid_macro_.uy(idx);
            if constexpr (D >= 3) u[2] = fluid_macro_.uz(idx);

            // ── Force: read λ n from ForceView (set by PhaseFieldCoupling) ──
            core::real_t force[D] = {};
            if (force_field_) {
                auto F = force_field_->force(idx);
                for (int d = 0; d < D; ++d) force[d] = F[d];  // λ n_d stored in force[d]
            }

            // ── Collision ──
            core::real_t g_out[Q];
            collision_(g_in, phi, u, force, nullptr, g_out);

            // ── SCATTER ──
            for (int i = 0; i < Q; ++i)
                g_pdfs_.f(idx, i, next_parity) = g_out[i];
        }
    }

private:
    domain::PdfView<SL>& g_pdfs_;
    domain::ScalarView& order_parameter_;
    domain::ForceView* force_field_;
    const domain::MacroView& fluid_macro_;
    CollisionType collision_;
};

} // namespace opencal::dynamics::phase_field
