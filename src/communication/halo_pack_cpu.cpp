// ============================================================================
//  halo_pack_cpu.cpp — CPU PDF pack / unpack implementations
// ============================================================================

#include <OpenCAL/communication/halo_pack_cpu.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

#include <omp.h>
#include <stdexcept>

namespace opencal::communication {

// ============================================================================
//  FullPdfPack
// ============================================================================

void FullPdfPack::pack(
    const SimulationAssembly::Distribution& dist,
    const std::vector<core::Index>& send_nodes,
    core::real_t* send_buf, int parity) const
{
    dispatch_by_lattice(dist.lattice_tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        auto& pdfs = std::any_cast<domain::PdfView<L>&>(
            const_cast<std::any&>(dist.pdf_view_any));
        constexpr int Q = L::Q;
        const int N = static_cast<int>(send_nodes.size());

        // SoA pack: send_buf[q * N + i] = pdfs.f(send_nodes[i], q, parity)
        #pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            core::Index ni = send_nodes[static_cast<std::size_t>(i)];
            for (int q = 0; q < Q; ++q) {
                send_buf[q * N + i] = pdfs.f(ni, q, parity);
            }
        }
    });
}

void FullPdfPack::unpack(
    SimulationAssembly::Distribution& dist,
    const std::vector<core::Index>& recv_nodes,
    const core::real_t* recv_buf, int parity) const
{
    dispatch_by_lattice(dist.lattice_tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        auto& pdfs = std::any_cast<domain::PdfView<L>&>(
            const_cast<std::any&>(dist.pdf_view_any));
        domain::MacroView* macro = nullptr;
        if (dist.macro_view) {
            macro = const_cast<domain::MacroView*>(&dist.macro_view.value());
        }
        constexpr int Q = L::Q;
        constexpr int D = L::D;
        const int N = static_cast<int>(recv_nodes.size());

        #pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            core::Index ni = recv_nodes[static_cast<std::size_t>(i)];
            core::real_t rho = 0;
            core::Vector<core::real_t, D> u{};

            for (int q = 0; q < Q; ++q) {
                core::real_t fq = recv_buf[q * N + i];
                pdfs.f(ni, q, parity) = fq;
                rho += fq;
                for (int d = 0; d < D; ++d) {
                    u[d] += fq * static_cast<core::real_t>(L::c[q][d]);
                }
            }
            if (macro) {
                macro->rho(ni) = rho;
                core::real_t inv_rho = (rho > 0.0) ? (1.0 / rho) : 0.0;
                if constexpr (D > 0) macro->ux(ni) = u[0] * inv_rho;
                if constexpr (D > 1) macro->uy(ni) = u[1] * inv_rho;
                if constexpr (D > 2) macro->uz(ni) = u[2] * inv_rho;
            }
        }
    });
}

// ============================================================================
//  MacroscopicPack
// ============================================================================
//
//  Sends only rho + u (D+1 scalars per face node).  On the receiver side,
//  each ghost node's PDF is reconstructed from equilibrium: f_q = f_eq(rho, u).
//
//  Buffer layout per node (SoA): [rho_0..rho_{N-1}, ux_0..ux_{N-1},
//  uy_0..uy_{N-1}, [uz_0..uz_{N-1}]].

void MacroscopicPack::pack(
    const SimulationAssembly::Distribution& dist,
    const std::vector<core::Index>& send_nodes,
    core::real_t* send_buf, int /*parity*/) const
{
    // Macroscopic fields are independent of parity — same rho,u for both.
    auto& macro = const_cast<domain::MacroView&>(*dist.macro_view);
    const int N = static_cast<int>(send_nodes.size());
    const int D = dist.d();  // 2 or 3

    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        core::Index ni = send_nodes[static_cast<std::size_t>(i)];
        send_buf[0 * N + i] = macro.rho(ni);
        send_buf[1 * N + i] = macro.ux(ni);
        send_buf[2 * N + i] = macro.uy(ni);
        if (D >= 3)
            send_buf[3 * N + i] = macro.uz(ni);
    }
}

void MacroscopicPack::unpack(
    SimulationAssembly::Distribution& dist,
    const std::vector<core::Index>& recv_nodes,
    const core::real_t* recv_buf, int parity) const
{
    dispatch_by_lattice(dist.lattice_tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        auto& pdfs = std::any_cast<domain::PdfView<L>&>(
            const_cast<std::any&>(dist.pdf_view_any));
        constexpr int Q = L::Q;
        constexpr int D = L::D;
        const int N = static_cast<int>(recv_nodes.size());

        #pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            core::Index ni = recv_nodes[static_cast<std::size_t>(i)];
            core::real_t rho = recv_buf[0 * N + i];
            core::Vector<core::real_t, D> u{};
            u[0] = recv_buf[1 * N + i];
            u[1] = recv_buf[2 * N + i];
            if constexpr (D >= 3)
                u[2] = recv_buf[3 * N + i];

            for (int q = 0; q < Q; ++q) {
                pdfs.f(ni, q, parity) = dynamics::compute_feq<L>(q, rho, u);
            }
        }
    });
}

// ============================================================================
//  Component registration
// ============================================================================

static const core::ComponentRegistrar<IHaloPackStrategy, FullPdfPack>
    _reg_full_pdf{"FullPdf"};

static const core::ComponentRegistrar<IHaloPackStrategy, MacroscopicPack>
    _reg_macro_pack{"Macroscopic"};

// ============================================================================
//  Factory (delegates to ComponentFactory)
// ============================================================================

std::unique_ptr<IHaloPackStrategy> create_pack_strategy(const std::string& mode)
{
    auto s = core::ComponentFactory<IHaloPackStrategy>::instance().create(mode);
    if (s) return s;
    else OPENCAL_WARN("Unsupported HaloPackStrategy ", mode, " Use default FullPdfPac.");

    // Fall back to FullPdfPack for unrecognised modes (conservative default).
    return std::make_unique<FullPdfPack>();
}

} // namespace opencal::communication
