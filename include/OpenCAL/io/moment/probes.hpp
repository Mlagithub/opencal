#pragma once
// ============================================================================
//  probes.hpp — point probes written as a long-format CSV
// ============================================================================
//
//  A probe is a named lattice node.  Each record writes one row per probe:
//
//      step,probe,rho,ux,uy[,uz],pi_xx,pi_xy,...
//
//  Long format keeps the header independent of the probe count, so probes can
//  be added between records without rewriting earlier rows.  Values are taken
//  from the view passed in, so the caller decides which layer to sample.

#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/moment/field_names.hpp>

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal::io::moment
{

    template <int D, class MacroT, class PiT>
    class ProbeRecorder
    {
    public:
        explicit ProbeRecorder(std::string path, int precision = 12)
            : path_(std::move(path)), precision_(precision),
              out_(path_, std::ios::binary | std::ios::trunc)
        {
            if (!out_)
                throw std::runtime_error("ProbeRecorder: cannot open " + path_);
            out_ << std::setprecision(precision_);
        }

        void add(std::string name, core::Index node)
        {
            probes_.push_back(Entry{std::move(name), node});
        }

        std::size_t size() const { return probes_.size(); }

        void record(std::uint64_t step,
                    const opencal::representation::moment::MomentView<D, MacroT, PiT> &view)
        {
            if (probes_.empty())
                return;

            if (!header_written_)
            {
                write_header();
                header_written_ = true;
            }

            for (const Entry &probe : probes_)
            {
                if (probe.node >= view.num_nodes())
                    throw std::out_of_range(
                        "ProbeRecorder: probe node outside the grid");

                out_ << step << ',' << std::quoted(probe.name) << ','
                     << view.rho(probe.node);

                for (int d = 0; d < D; ++d)
                    out_ << ',' << view.u(probe.node, d);
                for (int c = 0; c < opencal::representation::moment::MomentLayout<D>::n_pi; ++c)
                    out_ << ',' << view.pi(probe.node, c);

                out_ << '\n';
            }

            if (!out_)
                throw std::runtime_error("ProbeRecorder: write failed for " +
                                         path_);
        }

        void flush() { out_.flush(); }
        const std::string &path() const { return path_; }

    private:
        struct Entry
        {
            std::string name;
            core::Index node;
        };

        void write_header()
        {
            out_ << "step,probe,rho";
            for (const auto &name : velocity_component_names(D))
                out_ << ',' << name;
            for (const auto &name : pi_component_names<D>())
                out_ << ',' << name;
            out_ << '\n';
        }

        std::string path_;
        int precision_;
        std::ofstream out_;
        std::vector<Entry> probes_;
        bool header_written_ = false;
    };

} // namespace opencal::io::moment
