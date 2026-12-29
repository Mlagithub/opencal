#pragma once
// ============================================================================
//  representation_compiler.hpp — per-representation compiler bundle exports
// ============================================================================
//
//  Each representation owns its compiler bundle in its own translation unit
//  and exports it here; the registry only stores and looks up bundles, so
//  adding a representation means exporting one bundle, not editing the
//  registry.

#include <OpenCAL/pipeline/scheme_registry.hpp>

namespace opencal::pipeline
{

    const RepresentationCompiler &pdf_representation_compiler();
    const RepresentationCompiler &moment_representation_compiler();

} // namespace opencal::pipeline
