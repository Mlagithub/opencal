#pragma once
// ============================================================================
//  boundary_capabilities.hpp — representation and backend support matrix
// ============================================================================
//
//  A boundary kind is implemented per representation and backend, not once for
//  the whole engine.  This table records which combinations exist and why a
//  missing one is rejected, so configuration validation and diagnostics read
//  one source instead of each builder carrying its own whitelist.

#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/core/enums.hpp>

#include <string>

namespace opencal::boundaries
{

    struct BoundaryCapability
    {
        BoundaryKind kind;
        bool pdf = false;
        bool moment = false;
        bool pdf_cuda = false;
        bool moment_cuda = false;
        const char *pdf_reason = nullptr;
        const char *moment_reason = nullptr;
        const char *pdf_cuda_reason = nullptr;
        const char *moment_cuda_reason = nullptr;
    };

    inline constexpr BoundaryCapability kBoundaryCapabilities[] = {
        {BoundaryKind::VelocityInlet, true, true, true, true, nullptr, nullptr, nullptr, nullptr},
        {BoundaryKind::NeeVelocityInlet, true, false, true, false, nullptr,
         "the Moment representation implements VelocityInlet with its own projection and has no "
         "separate NeeVelocityInlet condition",
         nullptr, "the Moment representation has no NeeVelocityInlet condition"},
        {BoundaryKind::ZeroGradientOutlet, true, true, true, true, nullptr, nullptr, nullptr,
         nullptr},
        {BoundaryKind::ConvectiveOutlet, true, true, true, true, nullptr, nullptr, nullptr,
         nullptr},
        {BoundaryKind::PressureOutlet, true, true, true, true, nullptr, nullptr, nullptr, nullptr},
        {BoundaryKind::Symmetry, false, true, false, false,
         "the Pdf representation has no Symmetry boundary sweep; use the Moment representation or "
         "enable periodicity for that axis",
         nullptr, nullptr,
         "the device Moment backend applies only face patches and wall cut links; Symmetry has no "
         "device projection, use CpuSerial or CpuOmp"},
        {BoundaryKind::Periodic, false, true, false, false,
         "the Pdf representation resolves periodicity from the domain flags and has no Periodic "
         "boundary sweep; enable the periodic axis in Domain.Periodic instead",
         nullptr, nullptr,
         "the device Moment backend has no Periodic face patch; use CpuSerial or CpuOmp"},
        {BoundaryKind::BounceBack, true, true, true, true, nullptr, nullptr, nullptr, nullptr},
        {BoundaryKind::MovingWall, true, true, true, true, nullptr, nullptr, nullptr, nullptr},
        {BoundaryKind::CurvedWall, true, true, false, true, nullptr, nullptr,
         "the device Pdf backend has no kernel for CurvedWall; use CpuSerial or CpuOmp", nullptr},
    };

    inline const BoundaryCapability *find_boundary_capability(BoundaryKind kind)
    {
        for (const BoundaryCapability &capability : kBoundaryCapabilities)
            if (capability.kind == kind)
                return &capability;
        return nullptr;
    }

    inline const char *boundary_representation_name(RepresentationKind representation)
    {
        return representation == RepresentationKind::Moment ? "Moment" : "Pdf";
    }

    inline bool boundary_supported(RepresentationKind representation, BoundaryKind kind,
                                   BackendKind backend)
    {
        const BoundaryCapability *capability = find_boundary_capability(kind);
        if (capability == nullptr)
            return false;
        if (representation == RepresentationKind::Moment)
        {
            if (!capability->moment)
                return false;
            return backend != BackendKind::Cuda || capability->moment_cuda;
        }
        if (!capability->pdf)
            return false;
        return backend != BackendKind::Cuda || capability->pdf_cuda;
    }

    /// Empty when the combination is implemented; otherwise a message naming the
    /// boundary, representation and backend with the reason recorded in the table.
    inline std::string boundary_capability_error(RepresentationKind representation,
                                                 BoundaryKind kind, BackendKind backend)
    {
        const BoundaryCapability *capability = find_boundary_capability(kind);
        const std::string boundary_name = boundary_kind_name(kind);
        const std::string representation_name = boundary_representation_name(representation);
        if (capability == nullptr)
            return "boundary '" + boundary_name + "' has no capability entry for the " +
                   representation_name + " representation";
        if (representation == RepresentationKind::Moment)
        {
            if (!capability->moment)
                return "boundary '" + boundary_name + "' is not supported for the " +
                       representation_name + " representation: " +
                       (capability->moment_reason != nullptr ? capability->moment_reason
                                                             : "not implemented");
            if (backend == BackendKind::Cuda && !capability->moment_cuda)
                return "boundary '" + boundary_name + "' is not supported for the " +
                       representation_name + " representation on the Cuda backend: " +
                       (capability->moment_cuda_reason != nullptr ? capability->moment_cuda_reason
                                                                  : "no device projection");
            return {};
        }
        if (!capability->pdf)
            return "boundary '" + boundary_name + "' is not supported for the " +
                   representation_name + " representation: " +
                   (capability->pdf_reason != nullptr ? capability->pdf_reason : "not implemented");
        if (backend == BackendKind::Cuda && !capability->pdf_cuda)
            return "boundary '" + boundary_name + "' is not supported for the " +
                   representation_name + " representation on the Cuda backend: " +
                   (capability->pdf_cuda_reason != nullptr ? capability->pdf_cuda_reason
                                                           : "no device kernel");
        return {};
    }

} // namespace opencal::boundaries
