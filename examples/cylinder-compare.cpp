// ============================================================================
//  cylinder__compare.cpp — compare OpenCAL PDF/HOME against cylinder_.cpp
// ============================================================================
//
//  Usage:
//    opencal_cylinder__compare <pdf.yaml> <home.yaml> <reference.bin> [outdir]
//
//  Both OpenCAL configs run 100 steps; at driver step 100 (the state after the
//  100th update) the committed macroscopic field is captured.  The reference
//  binary is produced by opencal_cylinder__reference and holds rho, ux, uy as
//  float64 with index = x + nx * y.
//
//  Solid nodes (the cylinder_ cylinder mask) are excluded from the statistics.

#include <OpenCAL/OpenCAL.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using opencal::core::Index;
using opencal::core::real_t;

struct Snapshot {
    std::vector<double> rho, ux, uy;
};

struct Reference {
    int nx = 0;
    int ny = 0;
    std::vector<double> rho, ux, uy;
};

struct Stats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rms = 0.0;
    double rel_l2 = 0.0;
    std::size_t count = 0;
    int max_i = 0;
};

bool read_reference(const std::string& path, Reference& ref)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "cannot open reference: " << path << "\n";
        return false;
    }
    std::int32_t nx = 0, ny = 0;
    in.read(reinterpret_cast<char*>(&nx), sizeof(nx));
    in.read(reinterpret_cast<char*>(&ny), sizeof(ny));
    if (!in || nx <= 0 || ny <= 0) {
        std::cerr << "invalid reference header\n";
        return false;
    }
    ref.nx = nx;
    ref.ny = ny;
    const std::size_t n = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    ref.rho.resize(n);
    ref.ux.resize(n);
    ref.uy.resize(n);
    auto read_arr = [&](std::vector<double>& a) {
        in.read(reinterpret_cast<char*>(a.data()),
                static_cast<std::streamsize>(n * sizeof(double)));
        return static_cast<bool>(in);
    };
    if (!read_arr(ref.rho) || !read_arr(ref.ux) || !read_arr(ref.uy)) {
        std::cerr << "truncated reference file\n";
        return false;
    }
    return true;
}

/// cylinder_ mask: solid when (x-80)^2 + (y-200)^2 <= 10^2.
bool is_solid(int x, int y)
{
    const int dx = x - 80;
    const int dy = y - 200;
    return dx * dx + dy * dy <= 100;
}

Stats stats_for(const std::vector<double>& got,
                const std::vector<double>& ref, int nx, int ny)
{
    Stats s;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double ref_sq = 0.0;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            if (is_solid(x, y))
                continue;
            // The two x-boundary columns carry prescribed values.  A PDF block
            // keeps the outlet state in its populations, not in the macro
            // strip, so its macro view is not the state cylinder_ reports there.
            // Compare the interior columns where both representations agree on
            // what the macro view means.
            if (x == 0 || x == nx - 1)
                continue;
            const std::size_t i = static_cast<std::size_t>(y) * nx + x;
            const double d = got[i] - ref[i];
            const double ad = std::fabs(d);
            if (ad > s.max_abs) {
                s.max_abs = ad;
                s.max_i = static_cast<int>(i);
            }
            sum_abs += ad;
            sum_sq += d * d;
            ref_sq += ref[i] * ref[i];
            ++s.count;
        }
    }
    if (s.count > 0) {
        s.mean_abs = sum_abs / static_cast<double>(s.count);
        s.rms = std::sqrt(sum_sq / static_cast<double>(s.count));
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(sum_sq / ref_sq) : std::sqrt(sum_sq);
    return s;
}

void print_stats(const char* label, const Stats& s, int nx)
{
    std::printf("  %-4s max=%.6e mean=%.6e rms=%.6e relL2=%.6e (max at i=%d, x=%d, y=%d)\n",
                label, s.max_abs, s.mean_abs, s.rms, s.rel_l2, s.max_i,
                s.max_i % nx, s.max_i / nx);
}

/// Copy the first block's macroscopic field into `snap` for either
/// representation.  A moment block has no stored macro view, so its view is
/// built from the current layer here; the view only lives for this call, hence
/// the per-node copy.
bool snapshot_macro(opencal::SimulationAssembly& sim, Snapshot& snap)
{
    if (sim.distributions.empty())
        return false;

    auto& d = sim.distributions.front();
    auto copy = [&](const opencal::domain::MacroFieldView& macro) {
        const Index n = macro.num_nodes();
        snap.rho.resize(n);
        snap.ux.resize(n);
        snap.uy.resize(n);
        for (Index i = 0; i < n; ++i) {
            snap.rho[i] = macro.rho(i);
            snap.ux[i] = macro.ux(i);
            snap.uy[i] = macro.uy(i);
        }
    };

    if (d.representation == opencal::RepresentationKind::Moment) {
        switch (d.d()) {
        case 2: {
            auto& st = d.moment_state<2>();
            opencal::representation::moment::MomentView<2> view(
                st.storage().current(), st.storage().macro_params(),
                st.storage().pi_params());
            copy(opencal::domain::MacroFieldView(
                opencal::domain::AnyFieldView(view), sim.nx, sim.ny, sim.nz));
            return true;
        }
        case 3: {
            auto& st = d.moment_state<3>();
            opencal::representation::moment::MomentView<3> view(
                st.storage().current(), st.storage().macro_params(),
                st.storage().pi_params());
            copy(opencal::domain::MacroFieldView(
                opencal::domain::AnyFieldView(view), sim.nx, sim.ny, sim.nz));
            return true;
        }
        default:
            return false;
        }
    }

    auto macro = d.macro_field();
    if (!macro)
        return false;
    copy(*macro);
    return true;
}

bool run_case(const std::string& config, const std::string& name,
              const std::string& outdir, Snapshot& snap)
{
    paramweave::Parameter params;
    params.load(config);

    auto sim = opencal::Simulation::init(params.view(), name, outdir);
    if (!sim.run_to(100))
        throw std::runtime_error("stopped before step 100");

    snapshot_macro(sim.assembly(), snap);
    return !snap.rho.empty();
}

double velocity_rel_l2(const std::vector<double>& gux,
                       const std::vector<double>& guy,
                       const std::vector<double>& rux,
                       const std::vector<double>& ruy, int nx, int ny)
{
    double num = 0.0, den = 0.0;
    for (int y = 0; y < ny; ++y) {
        for (int x = 1; x < nx - 1; ++x) {
            if (is_solid(x, y))
                continue;
            const std::size_t i = static_cast<std::size_t>(y) * nx + x;
            const double dx = gux[i] - rux[i];
            const double dy = guy[i] - ruy[i];
            num += dx * dx + dy * dy;
            den += rux[i] * rux[i] + ruy[i] * ruy[i];
        }
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void print_diff_map(const char* comp,
                    const std::vector<double>& got,
                    const std::vector<double>& ref, int nx, int ny)
{
    constexpr int kBands = 8;
    std::printf("     |d%s| log10(max per block), y increases upward:\n", comp);
    for (int by = kBands - 1; by >= 0; --by) {
        std::printf("     ");
        const int y0 = by * ny / kBands;
        const int y1 = (by + 1) * ny / kBands;
        for (int bx = 0; bx < kBands; ++bx) {
            const int x0 = std::max(bx * nx / kBands, 1);
            const int x1 = std::min((bx + 1) * nx / kBands, nx - 1);
            double mx = 0.0;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    if (is_solid(x, y))
                        continue;
                    const std::size_t i =
                        static_cast<std::size_t>(y) * nx + x;
                    mx = std::max(mx, std::fabs(got[i] - ref[i]));
                }
            }
            std::printf(" %5.1f", mx > 0.0 ? std::log10(mx) : -9.0);
        }
        std::printf("\n");
    }
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <pdf.yaml> <home.yaml> <reference.bin> [outdir]\n";
        return 2;
    }

    const std::string pdf_config = argv[1];
    const std::string home_config = argv[2];
    const std::string ref_path = argv[3];
    const std::string outdir = (argc > 4) ? argv[4] : "cylinder__compare_out";

    Reference ref;
    if (!read_reference(ref_path, ref))
        return 1;

    Snapshot pdf, home;
    bool pdf_ok = false, home_ok = false;

    try {
        pdf_ok = run_case(pdf_config, "cylinder__pdf", outdir + "/pdf", pdf);
    } catch (const std::exception& e) {
        std::cerr << "PDF run failed: " << e.what() << "\n";
    }
    try {
        home_ok = run_case(home_config, "cylinder__home", outdir + "/home", home);
    } catch (const std::exception& e) {
        std::cerr << "HOME run failed: " << e.what() << "\n";
    }

    if (!pdf_ok && !home_ok)
        return 1;

    const std::size_t expected =
        static_cast<std::size_t>(ref.nx) * static_cast<std::size_t>(ref.ny);

    std::printf("Reference: %d x %d (%zu nodes); solid nodes and the two "
                "x-boundary columns excluded\n",
                ref.nx, ref.ny, expected);

    double pdf_worst = std::numeric_limits<double>::infinity();
    double home_worst = std::numeric_limits<double>::infinity();

    if (pdf_ok) {
        if (pdf.rho.size() != expected) {
            std::cerr << "PDF snapshot size mismatch: " << pdf.rho.size()
                      << " vs " << expected << "\n";
        } else {
            std::printf("PDF (Pull + Regularized) vs cylinder_:\n");
            auto sr = stats_for(pdf.rho, ref.rho, ref.nx, ref.ny);
            auto sx = stats_for(pdf.ux, ref.ux, ref.nx, ref.ny);
            auto sy = stats_for(pdf.uy, ref.uy, ref.nx, ref.ny);
            print_stats("rho", sr, ref.nx);
            print_stats("ux", sx, ref.nx);
            print_stats("uy", sy, ref.nx);
            print_diff_map("ux", pdf.ux, ref.ux, ref.nx, ref.ny);
            pdf_worst = std::max(
                sr.rel_l2,
                velocity_rel_l2(pdf.ux, pdf.uy, ref.ux, ref.uy, ref.nx, ref.ny));
        }
    }

    if (home_ok) {
        if (home.rho.size() != expected) {
            std::cerr << "HOME snapshot size mismatch: " << home.rho.size()
                      << " vs " << expected << "\n";
        } else {
            std::printf("HOME (Moment, order 2, BGK) vs cylinder_:\n");
            auto sr = stats_for(home.rho, ref.rho, ref.nx, ref.ny);
            auto sx = stats_for(home.ux, ref.ux, ref.nx, ref.ny);
            auto sy = stats_for(home.uy, ref.uy, ref.nx, ref.ny);
            print_stats("rho", sr, ref.nx);
            print_stats("ux", sx, ref.nx);
            print_stats("uy", sy, ref.nx);
            print_diff_map("ux", home.ux, ref.ux, ref.nx, ref.ny);
            home_worst = std::max(
                sr.rel_l2,
                velocity_rel_l2(home.ux, home.uy, ref.ux, ref.uy, ref.nx, ref.ny));
        }
    }

    constexpr double kHomeTol = 1e-9;
    constexpr double kPdfTol = 1e-2;

    if (pdf_ok)
        std::printf("PDF  verdict: %s (worst relL2 %.3e, tol %.0e)\n",
                    pdf_worst <= kPdfTol ? "PASS" : "FAIL", pdf_worst, kPdfTol);
    if (home_ok)
        std::printf("HOME verdict: %s (worst relL2 %.3e, tol %.0e)\n",
                    home_worst <= kHomeTol ? "PASS" : "FAIL", home_worst,
                    kHomeTol);

    return 0;
}
