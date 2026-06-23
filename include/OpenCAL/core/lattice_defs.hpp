#pragma once
// ============================================================================
//  lattice_defs.hpp — X-macro lattice system + dispatch + LatticeFactory
// ============================================================================
//
//  Single point of definition for all lattice types.  Adding a new lattice
//  (e.g. D3Q15) requires one line in OPENCAL_FOR_EACH_LATTICE.
//
//  Provides:
//    LatticeTag           — runtime enum
//    lattice_tag_of<L>    — compile-time → runtime mapping
//    lattice_q / lattice_d — dimensions from tag
//    dispatch_by_lattice  — runtime tag → compile-time type (5-way switch)
//    LatticeFactory       — centralized PdfView / dynamics creation

#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

#include <any>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>

namespace opencal {

// ============================================================================
//  1. X-macro — single point of definition
// ============================================================================
//  X(name, Q, D)

#define OPENCAL_FOR_EACH_LATTICE(X)  \
    X(D2Q5,   5,  2)                 \
    X(D2Q9,   9,  2)                 \
    X(D3Q7,   7,  3)                 \
    X(D3Q19, 19,  3)                 \
    X(D3Q27, 27,  3)

// ============================================================================
//  2. LatticeTag — runtime enum (auto-generated)
// ============================================================================

enum class LatticeTag {
#define LATTICE_ENUM(name, q, d) name,
    OPENCAL_FOR_EACH_LATTICE(LATTICE_ENUM)
#undef LATTICE_ENUM
};

// ============================================================================
//  3. lattice_tag_of — compile-time type → runtime tag
// ============================================================================

template <typename Lattice>
inline constexpr LatticeTag lattice_tag_of = LatticeTag::D2Q9;  // fallback

#define LATTICE_TAG_OF(name, q, d)                        \
    template <>                                           \
    inline constexpr LatticeTag                           \
    lattice_tag_of<core::lattice::name> = LatticeTag::name;

OPENCAL_FOR_EACH_LATTICE(LATTICE_TAG_OF)
#undef LATTICE_TAG_OF

// ============================================================================
//  4. lattice_q / lattice_d — dimensions from runtime tag
// ============================================================================

#define LATTICE_Q_CASE(name, q, d) case LatticeTag::name: return q;
#define LATTICE_D_CASE(name, q, d) case LatticeTag::name: return d;

inline int lattice_q(LatticeTag tag) {
    switch (tag) { OPENCAL_FOR_EACH_LATTICE(LATTICE_Q_CASE) }
    return 0;
}

inline int lattice_d(LatticeTag tag) {
    switch (tag) { OPENCAL_FOR_EACH_LATTICE(LATTICE_D_CASE) }
    return 0;
}

#undef LATTICE_Q_CASE
#undef LATTICE_D_CASE

// ============================================================================
//  5. lattice_name — human-readable string for diagnostics
// ============================================================================

#define LATTICE_NAME_CASE(name, q, d) case LatticeTag::name: return #name;

inline std::string_view lattice_name(LatticeTag tag) {
    switch (tag) { OPENCAL_FOR_EACH_LATTICE(LATTICE_NAME_CASE) }
    return "Unknown";
}

#undef LATTICE_NAME_CASE

// ============================================================================
//  6. dispatch_by_lattice — runtime tag → compile-time type
// ============================================================================
//  Usage:
//    dispatch_by_lattice(tag, [&](auto lat) {
//        using L = typename decltype(lat)::type;
//        // L is the compile-time lattice type (e.g. D2Q9)
//    });

#define DISPATCH_CASE(name, q, d) \
    case LatticeTag::name: f(core::type_identity<core::lattice::name>{}); break;

template <typename F>
void dispatch_by_lattice(LatticeTag tag, F&& f) {
    switch (tag) { OPENCAL_FOR_EACH_LATTICE(DISPATCH_CASE) }
}

#undef DISPATCH_CASE

// ============================================================================
//  7. LatticeFactory — centralized typed-view and dynamics creation
// ============================================================================

namespace core {

class LatticeFactory {
public:
    /// Create a typed PdfView<L> from a LatticeTag + FieldStorage.
    static std::any create_pdf_view(
        LatticeTag tag,
        domain::FieldStorage& storage,
        core::Index Nx, core::Index Ny, core::Index Nz,
        bool per_x, bool per_y, bool per_z)
    {
        std::any result;
        dispatch_by_lattice(tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            result = std::make_any<domain::PdfView<L>>(
                storage, Nx, Ny, Nz, bool{per_x}, bool{per_y}, bool{per_z});
        });
        return result;
    }

    /// Create a fluid collision dynamics (PdfView + MacroView).
    static std::unique_ptr<core::IDynamics> create_fluid_dynamics(
        LatticeTag tag,
        const std::string& collision_type,
        std::any& pdf_any,
        domain::MacroView& macro,
        core::real_t omega)
    {
        std::unique_ptr<core::IDynamics> result;
        dispatch_by_lattice(tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            auto& pdf = std::any_cast<domain::PdfView<L>&>(pdf_any);
            result = core::ComponentFactory<
                core::IDynamics,
                domain::PdfView<L>&,
                domain::MacroView&,
                core::real_t
            >::instance().create(collision_type, pdf, macro, omega);
        });
        return result;
    }

    /// Create a scalar collision dynamics (PdfView + ScalarView + fluid MacroView reference).
    static std::unique_ptr<core::IDynamics> create_scalar_dynamics(
        LatticeTag tag,
        const std::string& collision_type,
        std::any& pdf_any,
        domain::ScalarView& scalar,
        const domain::MacroView& fluid_macro,
        core::real_t omega)
    {
        std::unique_ptr<core::IDynamics> result;
        dispatch_by_lattice(tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            auto& pdf = std::any_cast<domain::PdfView<L>&>(pdf_any);
            result = core::ComponentFactory<
                core::IDynamics,
                domain::PdfView<L>&,
                domain::ScalarView&,
                const domain::MacroView&,
                core::real_t
            >::instance().create(collision_type, pdf, scalar, fluid_macro, omega);
        });
        return result;
    }
};

} // namespace core

// ============================================================================
//  8. CartOffset + d3q27_dir_to_cartesian — LBM direction → Cartesian offset
// ============================================================================
//
//  Maps D3Q27 direction indices (0..26) to their Cartesian offsets.
//  Used by MPI topology builders (domain decomposer, halo topology) during
//  cold-path initialisation, before a specific Lattice type is bound.
//  Long-term goal: replace with direct Lattice::c[i][d] access via
//  dispatch_by_lattice.

struct CartOffset { int dx = 0, dy = 0, dz = 0; };

inline CartOffset d3q27_dir_to_cartesian(int dir)
{
    switch (dir) {
    case  0: return { 0,  0,  0};   // rest
    // faces
    case  1: return {+1,  0,  0};
    case  2: return {-1,  0,  0};
    case  3: return { 0, +1,  0};
    case  4: return { 0, -1,  0};
    case  5: return { 0,  0, +1};
    case  6: return { 0,  0, -1};
    // edges
    case  7: return {+1, +1,  0};
    case  8: return {-1, -1,  0};
    case  9: return {+1, -1,  0};
    case 10: return {-1, +1,  0};
    case 11: return {+1,  0, +1};
    case 12: return {-1,  0, -1};
    case 13: return {+1,  0, -1};
    case 14: return {-1,  0, +1};
    case 15: return { 0, +1, +1};
    case 16: return { 0, -1, -1};
    case 17: return { 0, +1, -1};
    case 18: return { 0, -1, +1};
    // corners
    case 19: return {+1, +1, +1};
    case 20: return {-1, -1, -1};
    case 21: return {+1, -1, +1};
    case 22: return {-1, +1, -1};
    case 23: return {+1, +1, -1};
    case 24: return {-1, -1, +1};
    case 25: return {+1, -1, -1};
    case 26: return {-1, +1, +1};
    default: return { 0,  0,  0};
    }
}

inline CartOffset get_lattice_offset(LatticeTag tag, int dir)
{
    CartOffset off{0, 0, 0};
    dispatch_by_lattice(tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        if (dir >= 0 && dir < L::Q) {
            off.dx = L::c[dir][0];
            off.dy = L::c[dir][1];
            if constexpr (L::D > 2) {
                off.dz = L::c[dir][2];
            } else {
                off.dz = 0;
            }
        }
    });
    return off;
}

inline int cartesian_to_d3q27_dir(int dx, int dy, int dz)
{
    for (int d = 0; d < 27; ++d) {
        auto off = d3q27_dir_to_cartesian(d);
        if (off.dx == dx && off.dy == dy && off.dz == dz)
            return d;
    }
    return -1;
}

} // namespace opencal

// cleanup internal macros
#undef OPENCAL_FOR_EACH_LATTICE
