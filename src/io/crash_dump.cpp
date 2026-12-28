#include <OpenCAL/io/crash_dump.hpp>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal::io
{

    template <typename Lattice>
    void CrashDump<Lattice>::dump(const opencal::representation::pdf::PdfView<Lattice> &pdfs,
                                  const opencal::representation::pdf::MacroView &macro,
                                  const domain::FlagField &flag_field, core::Index step, int parity,
                                  uint64_t err_mask,
                                  const opencal::representation::pdf::ScalarView *temperature,
                                  const domain::ForceView *force_field)
    {
        // Create crash directory with timestamp
        auto now = std::chrono::system_clock::now();
        auto tt = std::chrono::system_clock::to_time_t(now);
        std::tm tm_buf;
#ifdef _WIN32
        localtime_s(&tm_buf, &tt);
#else
        localtime_r(&tt, &tm_buf);
#endif
        std::ostringstream dirname;
        dirname << crash_root_ << "/crash_" << std::setw(4) << std::setfill('0')
                << (tm_buf.tm_year + 1900) << std::setw(2) << (tm_buf.tm_mon + 1) << std::setw(2)
                << tm_buf.tm_mday << "_" << std::setw(2) << tm_buf.tm_hour << std::setw(2)
                << tm_buf.tm_min << std::setw(2) << tm_buf.tm_sec << "_step" << std::setw(8)
                << std::setfill('0') << step;

        std::string dir = dirname.str();
        try
        {
            std::filesystem::create_directories(dir);
        }
        catch (const std::exception &ex)
        {
            OPENCAL_ERROR("CrashDump: failed to create directory '", dir, "': ", ex.what());
            return; // Cannot write dump without a directory
        }

        OPENCAL_ERROR("=== CRASH DUMP at step ", std::to_string(step), " err_mask=0x",
                      std::to_string(err_mask), " → ", dir, " ===");

        core::Index N = pdfs.num_nodes();

        // 1. Metadata
        {
            std::ofstream out(dir + "/metadata.txt");
            if (!out.is_open())
            {
                OPENCAL_WARN("CrashDump: cannot write metadata.txt in '", dir, "'");
            }
            else
            {
                out << "Crash Dump Report\n"
                    << "=================\n"
                    << "Timestamp: " << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S") << "\n"
                    << "Step:      " << step << "\n"
                    << "Parity:    " << parity << "\n"
                    << "Grid:      " << macro.nx() << " x " << macro.ny() << " x " << macro.nz()
                    << " (" << N << " nodes)\n"
                    << "ErrorMask: 0x" << std::hex << err_mask << std::dec << "\n"
                    << "  Bit 0 (neg ρ):   " << ((err_mask & 1) ? "YES" : "no") << "\n"
                    << "  Bit 1 (NaN ρ):   " << ((err_mask & 2) ? "YES" : "no") << "\n"
                    << "  Bit 2 (Ma≥cs):   " << ((err_mask & 4) ? "YES" : "no") << "\n";
                OPENCAL_DEBUG("CrashDump: metadata.txt written");
            }
        }

        // 2. PDFs raw binary (for potential restart from debugger)
        {
            std::ofstream out(dir + "/pdfs_parity0.bin", std::ios::binary);
            if (!out.is_open())
            {
                OPENCAL_WARN("CrashDump: cannot write pdfs_parity0.bin in '", dir, "'");
            }
            else
            {
                for (int q = 0; q < Q; ++q)
                    for (core::Index i = 0; i < N; ++i)
                        out.write(reinterpret_cast<const char *>(&pdfs.f(i, q, 0)),
                                  sizeof(core::real_t));
                OPENCAL_DEBUG("CrashDump: pdfs_parity0.bin written (", Q * N, " values)");
            }
        }
        {
            std::ofstream out(dir + "/pdfs_parity1.bin", std::ios::binary);
            if (!out.is_open())
            {
                OPENCAL_WARN("CrashDump: cannot write pdfs_parity1.bin in '", dir, "'");
            }
            else
            {
                for (int q = 0; q < Q; ++q)
                    for (core::Index i = 0; i < N; ++i)
                        out.write(reinterpret_cast<const char *>(&pdfs.f(i, q, 1)),
                                  sizeof(core::real_t));
                OPENCAL_DEBUG("CrashDump: pdfs_parity1.bin written");
            }
        }

        // 3. Macro VTK for ParaView visualization
        {
            VtkXmlWriter vti(dir + "/macro.vti", domain::AnyFieldView(macro), macro.nx(),
                             macro.ny(), macro.nz());
            vti.add_scalar("density", macro.rho_data());
            vti.add_vector("velocity", macro.ux_data(), macro.uy_data(), macro.uz_data());
            vti.set_field_data("Step", step);
            vti.set_field_data("ErrorMask", err_mask);
            vti.write();
        }

        // 4. Divergence report: find worst nodes
        {
            std::ofstream out(dir + "/divergence_report.txt");
            if (!out.is_open())
            {
                OPENCAL_WARN("CrashDump: cannot write divergence_report.txt in '", dir, "'");
            }
            else
            {
                out << "# Divergence Report — worst 50 nodes\n"
                    << "# idx,x,y,z,rho,ux,uy,uz,flag\n";

                std::vector<std::pair<double, core::Index>> bad;
                for (core::Index i = 0; i < N; ++i)
                {
                    double score = 0.0;
                    core::real_t rho = macro.rho(i);
                    if (rho <= 0.0)
                        score += 1e10 - rho;
                    if (std::isnan(rho))
                        score += 1e12;
                    double u2 = macro.ux(i) * macro.ux(i) + macro.uy(i) * macro.uy(i) +
                                macro.uz(i) * macro.uz(i);
                    if (u2 > 1.0 / 3.0)
                        score += u2;
                    if (score > 0)
                        bad.push_back({score, i});
                }
                std::sort(bad.begin(), bad.end(),
                          [](auto &a, auto &b) { return a.first > b.first; });

                core::Index count = std::min<core::Index>(50, static_cast<core::Index>(bad.size()));
                const core::Index cnx = macro.nx();
                const core::Index cny = macro.ny();
                for (core::Index k = 0; k < count; ++k)
                {
                    core::Index i = bad[k].second;
                    core::Index x = i % cnx;
                    core::Index yz = i / cnx;
                    core::Index y = yz % cny;
                    core::Index z = yz / cny;
                    out << i << "," << x << "," << y << "," << z << "," << macro.rho(i) << ","
                        << macro.ux(i) << "," << macro.uy(i) << "," << macro.uz(i) << ","
                        << static_cast<int>(flag_field.get_flag(i)) << "\n";
                }
                OPENCAL_DEBUG("CrashDump: divergence_report.txt written (", count, " nodes)");
            } // end if (out.is_open())
        }

        OPENCAL_ERROR("Crash dump complete: ", dir);
    }

    // Explicit instantiations
    template class CrashDump<core::lattice::D2Q9>;
    template class CrashDump<core::lattice::D3Q19>;
    template class CrashDump<core::lattice::D3Q27>;

} // namespace opencal::io
