#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>

#include "moment_builder_impl.hpp"

namespace opencal::pipeline
{
    template class MomentAssembler<core::lattice::D3Q27, dynamics::relaxation::NoSgs>;
    template class MomentAssembler<core::lattice::D3Q27, dynamics::SmagorinskySgs>;
    template class MomentAssembler<core::lattice::D3Q27, dynamics::WaleSgs>;
} // namespace opencal::pipeline
