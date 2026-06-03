#pragma once

#include <OpenCAL/lbm/observers/interface.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/core/math/vector.hpp>
#include <vector>
#include <string>
#include <fstream>

namespace opencal::lbm::observers {

/**
 * @brief Observer that computes aerodynamic drag and lift forces on solid boundaries.
 * 
 * Uses the Momentum Exchange Method (MEM) on boundary nodes to calculate the force vector.
 * 
 * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
 */
template <typename Lattice>
class DragForce : public IObserver {
public:
    DragForce(const domain::PdfField<Lattice>& pdfs, 
              std::vector<core::Index> boundary_indices,
              core::Index interval,
              const std::string& filepath)
        : pdfs_(pdfs), boundary_indices_(std::move(boundary_indices)), interval_(interval), out_(filepath) {
        if (out_.is_open()) {
            out_ << "Step,ForceX,ForceY,ForceZ\n";
        }
    }

    ~DragForce() {
        if (out_.is_open()) {
            out_.close();
        }
    }

    void process(core::Index step) override {
        if (step % interval_ != 0) return;
        if (!out_.is_open()) return;

        core::Vector<core::real_t, 3> force;

        // The newly computed state after step collision/stream is at parity: (step + 1) % 2
        int active_parity = static_cast<int>((step + 1) % 2);

        for (core::Index idx : boundary_indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                core::real_t f_in = pdfs_.f(idx, i, active_parity);
                core::real_t f_out = pdfs_.f(idx, Lattice::opp[i], active_parity);
                core::real_t diff = f_in + f_out;

                force[0] += diff * static_cast<core::real_t>(Lattice::cx[i]);
                force[1] += diff * static_cast<core::real_t>(Lattice::cy[i]);
                if constexpr (Lattice::D >= 3) {
                    force[2] += diff * static_cast<core::real_t>(Lattice::cz[i]);
                }
            }
        }

        out_ << step << "," << force[0] << "," << force[1] << "," << force[2] << "\n";
    }

private:
    const domain::PdfField<Lattice>& pdfs_;
    std::vector<core::Index> boundary_indices_;
    core::Index interval_;
    std::ofstream out_;
};

} // namespace opencal::lbm::observers
