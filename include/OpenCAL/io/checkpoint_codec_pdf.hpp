#pragma once

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/io/ICheckpointCodec.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>

#include <iosfwd>

namespace opencal::io {

/**
 * @brief Restart codec for the PDF representation.
 *
 * The on-disk layout is unchanged from the historical checkpoint format:
 * a fixed header (magic, version, node and direction counts, step, parity,
 * optional-field flags, MPI block metadata), then both parities of the
 * distribution, the macroscopic field, the flag field, optional scalar and
 * force fields, and a trailing checksum.
 *
 * The codec holds references to the state it serialises, so `write` runs on
 * the simulation state and `read` restores into it.  The same object may be
 * reused for both after its fields are filled.
 */
template <typename Lattice>
class PdfCheckpointCodec final : public ICheckpointCodec {
public:
    /// Where this block sits in the global grid.  Zero in a serial run.
    struct BlockInfo {
        core::Index off_x = 0, off_y = 0, off_z = 0;
        core::Index nx = 0, ny = 0, nz = 0;
    };

    PdfCheckpointCodec(opencal::representation::pdf::PdfView<Lattice>& pdfs,
                       opencal::representation::pdf::MacroView& macro,
                       domain::FlagField& flag_field,
                       pipeline::TimeStepManager& time_step,
                       opencal::representation::pdf::ScalarView* temperature = nullptr,
                       domain::ForceView* force_field = nullptr,
                       BlockInfo block = {});

    core::RepresentationKind representation() const override;

    void write(std::ostream& out) const override;
    void read(std::istream& in) override;

    const pipeline::TimeStepManager& time_step() const { return time_step_; }

private:
    opencal::representation::pdf::PdfView<Lattice>& pdfs_;
    opencal::representation::pdf::MacroView& macro_;
    domain::FlagField& flag_field_;
    pipeline::TimeStepManager& time_step_;
    opencal::representation::pdf::ScalarView* temperature_;
    domain::ForceView* force_field_;
    BlockInfo block_;
};

extern template class PdfCheckpointCodec<core::lattice::D2Q9>;
extern template class PdfCheckpointCodec<core::lattice::D3Q19>;
extern template class PdfCheckpointCodec<core::lattice::D3Q27>;

} // namespace opencal::io
