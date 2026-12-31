#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>

#include "moment_builder_impl.hpp"

namespace opencal::pipeline
{
    template class MomentAssembler<core::lattice::D2Q9, dynamics::relaxation::NoSgs>;
    template class MomentAssembler<core::lattice::D2Q9, dynamics::SmagorinskySgs>;
    template class MomentAssembler<core::lattice::D2Q9, dynamics::WaleSgs>;
} // namespace opencal::pipeline
