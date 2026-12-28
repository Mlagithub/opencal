// ============================================================================
//  halo_pack_cpu.cpp — CPU halo codecs and payload selection
// ============================================================================

#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>

#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/io/logger.hpp>

#include <omp.h>

#include <stdexcept>

namespace opencal::pipeline::pdf
{

    namespace
    {

        // ============================================================================
        //  FullPdfCodec — exchange every distribution value
        // ============================================================================

        class FullPdfCodec final : public communication::IHaloCodec
        {
          public:
            explicit FullPdfCodec(SimulationAssembly::Distribution &dist) : dist_(dist)
            {
            }

            core::Index payload_size() const override
            {
                return dist_.q();
            }

            void pack(core::span<const core::Index> nodes, core::real_t *out,
                      int parity) const override
            {
                dispatch_by_lattice(dist_.lattice_tag,
                                    [&](auto lat)
                                    {
                                        using L = typename decltype(lat)::type;
                                        auto &pdfs = dist_.pdf_view<L>();
                                        constexpr int Q = L::Q;
                                        const int N = static_cast<int>(nodes.size());

// SoA pack: out[q * N + i] = pdfs.f(nodes[i], q, parity)
#pragma omp parallel for
                                        for (int i = 0; i < N; ++i)
                                        {
                                            core::Index ni = nodes[static_cast<std::size_t>(i)];
                                            for (int q = 0; q < Q; ++q)
                                            {
                                                out[q * N + i] = pdfs.f(ni, q, parity);
                                            }
                                        }
                                    });
            }

            void unpack(core::span<const core::Index> nodes, const core::real_t *in,
                        int parity) override
            {
                dispatch_by_lattice(dist_.lattice_tag,
                                    [&](auto lat)
                                    {
                                        using L = typename decltype(lat)::type;
                                        auto &pdfs = dist_.pdf_view<L>();
                                        opencal::representation::pdf::MacroView *macro =
                                            dist_.macro_view ? &*dist_.macro_view : nullptr;
                                        constexpr int Q = L::Q;
                                        constexpr int D = L::D;
                                        const int N = static_cast<int>(nodes.size());

#pragma omp parallel for
                                        for (int i = 0; i < N; ++i)
                                        {
                                            core::Index ni = nodes[static_cast<std::size_t>(i)];
                                            core::real_t rho = 0;
                                            core::Vector<core::real_t, D> u{};

                                            for (int q = 0; q < Q; ++q)
                                            {
                                                core::real_t fq = in[q * N + i];
                                                pdfs.f(ni, q, parity) = fq;
                                                rho += fq;
                                                for (int d = 0; d < D; ++d)
                                                {
                                                    u[d] +=
                                                        fq * static_cast<core::real_t>(L::c[q][d]);
                                                }
                                            }
                                            if (macro)
                                            {
                                                macro->rho(ni) = rho;
                                                core::real_t inv_rho =
                                                    (rho > 0.0) ? (1.0 / rho) : 0.0;
                                                if constexpr (D > 0)
                                                    macro->ux(ni) = u[0] * inv_rho;
                                                if constexpr (D > 1)
                                                    macro->uy(ni) = u[1] * inv_rho;
                                                if constexpr (D > 2)
                                                    macro->uz(ni) = u[2] * inv_rho;
                                            }
                                        }
                                    });
            }

          private:
            SimulationAssembly::Distribution &dist_;
        };

        // ============================================================================
        //  MacroscopicCodec — exchange rho + u and rebuild f_eq on the receiver
        // ============================================================================
        //
        //  Buffer layout per node (SoA): [rho_0..rho_{N-1}, ux_0..ux_{N-1},
        //  uy_0..uy_{N-1}, [uz_0..uz_{N-1}]].

        class MacroscopicCodec final : public communication::IHaloCodec
        {
          public:
            explicit MacroscopicCodec(SimulationAssembly::Distribution &dist) : dist_(dist)
            {
            }

            core::Index payload_size() const override
            {
                return static_cast<core::Index>(dist_.d() + 1);
            }

            void pack(core::span<const core::Index> nodes, core::real_t *out,
                      int /*parity*/) const override
            {
                // Macroscopic fields are independent of parity — same rho,u for both.
                const opencal::representation::pdf::MacroView &macro = *dist_.macro_view;
                const int N = static_cast<int>(nodes.size());
                const int D = dist_.d();

#pragma omp parallel for
                for (int i = 0; i < N; ++i)
                {
                    core::Index ni = nodes[static_cast<std::size_t>(i)];
                    out[0 * N + i] = macro.rho(ni);
                    out[1 * N + i] = macro.ux(ni);
                    out[2 * N + i] = macro.uy(ni);
                    if (D >= 3)
                        out[3 * N + i] = macro.uz(ni);
                }
            }

            void unpack(core::span<const core::Index> nodes, const core::real_t *in,
                        int parity) override
            {
                dispatch_by_lattice(dist_.lattice_tag,
                                    [&](auto lat)
                                    {
                                        using L = typename decltype(lat)::type;
                                        auto &pdfs = dist_.pdf_view<L>();
                                        constexpr int Q = L::Q;
                                        constexpr int D = L::D;
                                        const int N = static_cast<int>(nodes.size());

#pragma omp parallel for
                                        for (int i = 0; i < N; ++i)
                                        {
                                            core::Index ni = nodes[static_cast<std::size_t>(i)];
                                            core::real_t rho = in[0 * N + i];
                                            core::Vector<core::real_t, D> u{};
                                            u[0] = in[1 * N + i];
                                            u[1] = in[2 * N + i];
                                            if constexpr (D >= 3)
                                                u[2] = in[3 * N + i];

                                            for (int q = 0; q < Q; ++q)
                                            {
                                                pdfs.f(ni, q, parity) =
                                                    dynamics::compute_feq<L>(q, rho, u);
                                            }
                                        }
                                    });
            }

          private:
            SimulationAssembly::Distribution &dist_;
        };

    } // namespace

    // ============================================================================
    //  Strategy: codec construction
    // ============================================================================

    std::unique_ptr<communication::IHaloCodec> FullPdfPack::make_codec(
        SimulationAssembly::Distribution &dist) const
    {
        return std::make_unique<FullPdfCodec>(dist);
    }

    std::unique_ptr<communication::IHaloCodec> MacroscopicPack::make_codec(
        SimulationAssembly::Distribution &dist) const
    {
        if (!dist.macro_view)
        {
            throw std::invalid_argument(
                "MacroscopicPack requires a distribution with macro fields");
        }
        return std::make_unique<MacroscopicCodec>(dist);
    }

    // ============================================================================
    //  Component registration
    // ============================================================================

    using HaloPackRegistry = core::Registry<std::string, std::unique_ptr<IHaloPackStrategy>>;

    static const core::Registrar<HaloPackRegistry, FullPdfPack> _reg_full_pdf{
        HaloPackRegistry::instance(), "FullPdf"};

    static const core::Registrar<HaloPackRegistry, MacroscopicPack> _reg_macro_pack{
        HaloPackRegistry::instance(), "Macroscopic"};

    // ============================================================================
    //  Factory (delegates to core::Registry)
    // ============================================================================

    std::unique_ptr<IHaloPackStrategy> create_pack_strategy(const std::string &mode)
    {
        auto s = HaloPackRegistry::instance().try_create(mode);
        if (s)
            return s;
        else
            OPENCAL_WARN("Unsupported HaloPackStrategy ", mode, " Use default FullPdfPac.");

        // Fall back to FullPdfPack for unrecognised modes (conservative default).
        return std::make_unique<FullPdfPack>();
    }

} // namespace opencal::pipeline::pdf
