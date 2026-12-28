#pragma once

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::dynamics::phase_field
{

    // Pull in names from enclosing scopes
    using core::real_t;

    template <typename Lattice> struct ChemicalPotential
    {
        real_t beta;
        real_t kappa;
        real_t phi_A;
        real_t phi_B;

        ChemicalPotential() : beta(1.0), kappa(0.01), phi_A(-1.0), phi_B(1.0)
        {
        }
        ChemicalPotential(real_t b, real_t k, real_t pA, real_t pB)
            : beta(b), kappa(k), phi_A(pA), phi_B(pB)
        {
        }

        OPENCAL_HOST_DEV real_t df_dphi(real_t phi) const
        {
            real_t dA = phi - phi_A;
            real_t dB = phi - phi_B;
            real_t sum_AB = phi_A + phi_B;
            return real_t(2) * beta * dA * dB * (real_t(2) * phi - sum_AB);
        }

        OPENCAL_HOST_DEV real_t compute(real_t phi_local, real_t laplacian) const
        {
            return df_dphi(phi_local) - kappa * laplacian;
        }

        template <typename PhiAccessor>
        OPENCAL_HOST_DEV real_t laplacian(real_t phi_local, const PhiAccessor &phi_neighbor) const
        {
            real_t lap = 0;
            for (int i = 0; i < Lattice::Q; ++i)
            {
                lap += Lattice::w_at(i) * (phi_neighbor(i) - phi_local);
            }
            return real_t(2) / Lattice::cs_sq * lap;
        }

        template <typename PhiAccessor, int D = Lattice::D>
        OPENCAL_HOST_DEV void gradient(const PhiAccessor &phi_neighbor, real_t grad[]) const
        {
            real_t inv_cs2 = real_t(1) / Lattice::cs_sq;
            for (int d = 0; d < D; ++d)
                grad[d] = 0;
            for (int i = 0; i < Lattice::Q; ++i)
            {
                real_t w_i = Lattice::w_at(i);
                for (int d = 0; d < D; ++d)
                {
                    grad[d] += w_i * phi_neighbor(i) * static_cast<real_t>(Lattice::c_at(i, d));
                }
            }
            for (int d = 0; d < D; ++d)
                grad[d] *= inv_cs2;
        }
    };

} // namespace opencal::dynamics::phase_field
