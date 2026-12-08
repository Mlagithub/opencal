#pragma once
// ============================================================================
//  force_csv.hpp — per-step force coefficients, total and per zone
// ============================================================================
//
//  One row per step:
//
//      step,cd,cl,cm,z0_cd,z0_cl,z0_cm,z1_cd,...
//
//  The zone count is fixed when the first row is written, so the header is
//  emitted once and a later change is reported as an error instead of silently
//  shifting columns.  Zone coefficients use the same reference area and centre
//  as the total, which makes them directly comparable.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/force_accumulator.hpp>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace opencal::io::moment
{

    template <int D>
    class ForceCsvWriter
    {
    public:
        explicit ForceCsvWriter(std::string path, int precision = 12)
            : path_(std::move(path)), precision_(precision),
              out_(path_, std::ios::binary | std::ios::trunc)
        {
            if (!out_)
                throw std::runtime_error("ForceCsvWriter: cannot open " + path_);
            out_ << std::setprecision(precision_);
        }

        void write(std::uint64_t step,
                   const domain::ForceAccumulator<D> &force)
        {
            const std::size_t zones = force.num_zones();
            if (!header_written_)
            {
                write_header(zones);
                zones_ = zones;
            }
            else if (zones != zones_)
            {
                throw std::runtime_error(
                    "ForceCsvWriter: zone count changed after the header");
            }

            const auto total = force.coefficients();
            out_ << step << ',' << total.cd << ',' << total.cl << ','
                 << total.cm;

            for (std::size_t z = 0; z < zones; ++z)
            {
                const auto c =
                    force.zone_coefficients(static_cast<int>(z));
                out_ << ',' << c.cd << ',' << c.cl << ',' << c.cm;
            }
            out_ << '\n';

            if (!out_)
                throw std::runtime_error("ForceCsvWriter: write failed for " +
                                         path_);
        }

        void flush() { out_.flush(); }
        const std::string &path() const { return path_; }

    private:
        void write_header(std::size_t zones)
        {
            out_ << "step,cd,cl,cm";
            for (std::size_t z = 0; z < zones; ++z)
                out_ << ",z" << z << "_cd,z" << z << "_cl,z" << z << "_cm";
            out_ << '\n';
            header_written_ = true;
        }

        std::string path_;
        int precision_;
        std::ofstream out_;
        std::size_t zones_ = std::numeric_limits<std::size_t>::max();
        bool header_written_ = false;
    };

} // namespace opencal::io::moment
