#pragma once
// ============================================================================
//  lattice_defs.hpp — X-macro lattice system + dispatch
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

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice_index.hpp>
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

namespace opencal
{

    // ============================================================================
    //  1. X-macro — single point of definition
    // ============================================================================
    //  X(name, Q, D)

#define OPENCAL_FOR_EACH_LATTICE(X)                                                                \
    X(D2Q5, 5, 2)                                                                                  \
    X(D2Q9, 9, 2)                                                                                  \
    X(D3Q7, 7, 3)                                                                                  \
    X(D3Q19, 19, 3)                                                                                \
    X(D3Q27, 27, 3)

    // ============================================================================
    //  2. LatticeTag — runtime enum (auto-generated)
    // ============================================================================

    enum class LatticeTag
    {
#define LATTICE_ENUM(name, q, d) name,
        OPENCAL_FOR_EACH_LATTICE(LATTICE_ENUM)
#undef LATTICE_ENUM
    };

    // ============================================================================
    //  3. lattice_tag_of — compile-time type → runtime tag
    // ============================================================================

    template <typename Lattice>
    inline constexpr LatticeTag lattice_tag_of = LatticeTag::D2Q9; // fallback

#define LATTICE_TAG_OF(name, q, d)                                                                 \
    template <> inline constexpr LatticeTag lattice_tag_of<core::lattice::name> = LatticeTag::name;

    OPENCAL_FOR_EACH_LATTICE(LATTICE_TAG_OF)
#undef LATTICE_TAG_OF

    // ============================================================================
    //  4. lattice_q / lattice_d — dimensions from runtime tag
    // ============================================================================

#define LATTICE_Q_CASE(name, q, d)                                                                 \
    case LatticeTag::name:                                                                         \
        return q;
#define LATTICE_D_CASE(name, q, d)                                                                 \
    case LatticeTag::name:                                                                         \
        return d;

    inline int lattice_q(LatticeTag tag)
    {
        switch (tag)
        {
            OPENCAL_FOR_EACH_LATTICE(LATTICE_Q_CASE)
        }
        return 0;
    }

    inline int lattice_d(LatticeTag tag)
    {
        switch (tag)
        {
            OPENCAL_FOR_EACH_LATTICE(LATTICE_D_CASE)
        }
        return 0;
    }

#undef LATTICE_Q_CASE
#undef LATTICE_D_CASE

    // ============================================================================
    //  5. lattice_name — human-readable string for diagnostics
    // ============================================================================

#define LATTICE_NAME_CASE(name, q, d)                                                              \
    case LatticeTag::name:                                                                         \
        return #name;

    inline std::string_view lattice_name(LatticeTag tag)
    {
        switch (tag)
        {
            OPENCAL_FOR_EACH_LATTICE(LATTICE_NAME_CASE)
        }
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

#define DISPATCH_CASE(name, q, d)                                                                  \
    case LatticeTag::name:                                                                         \
        f(core::type_identity<core::lattice::name>{});                                             \
        break;

    template <typename F> void dispatch_by_lattice(LatticeTag tag, F &&f)
    {
        switch (tag)
        {
            OPENCAL_FOR_EACH_LATTICE(DISPATCH_CASE)
        }
    }

#undef DISPATCH_CASE

    // ============================================================================
    //  7. Direction table queries — lattice direction ↔ Cartesian offset
    // ============================================================================
    //
    //  The lattice velocity table is the only direction source.  Callers that
    //  operate on a runtime tag query these helpers instead of hard-coding
    //  offsets or direction orders.

    inline core::LatticeIndex lattice_offset(LatticeTag tag, int direction)
    {
        int direction_count = 0;
        dispatch_by_lattice(tag,
                            [&](auto lattice_type_tag)
                            {
                                using lattice_type = typename decltype(lattice_type_tag)::type;
                                direction_count = lattice_type::Q;
                            });
        ASSERT_ENSURE(direction_count > 0, ConfigValidationFailed, "LatticeDefs",
                      "unknown lattice tag " + std::to_string(static_cast<int>(tag)));
        ASSERT_ENSURE(direction >= 0 && direction < direction_count, ConfigValidationFailed,
                      "LatticeDefs",
                      "direction " + std::to_string(direction) +
                          " is outside the lattice direction table [0, " +
                          std::to_string(direction_count) + ")");

        core::LatticeIndex offset{0, 0, 0};
        dispatch_by_lattice(tag,
                            [&](auto lattice_type_tag)
                            {
                                using lattice_type = typename decltype(lattice_type_tag)::type;
                                offset.x = lattice_type::c[direction][0];
                                offset.y = lattice_type::c[direction][1];
                                offset.z = lattice_type::D > 2 ? lattice_type::c[direction][2] : 0;
                            });
        return offset;
    }

    inline int lattice_direction_from_offset(LatticeTag tag, const core::LatticeIndex &offset)
    {
        int direction = -1;
        int direction_count = 0;
        dispatch_by_lattice(tag,
                            [&](auto lattice_type_tag)
                            {
                                using lattice_type = typename decltype(lattice_type_tag)::type;
                                direction_count = lattice_type::Q;
                                for (int candidate = 0; candidate < lattice_type::Q; ++candidate)
                                {
                                    const bool matches_z =
                                        lattice_type::D > 2
                                            ? lattice_type::c[candidate][2] == offset.z
                                            : offset.z == 0;
                                    if (lattice_type::c[candidate][0] == offset.x &&
                                        lattice_type::c[candidate][1] == offset.y && matches_z)
                                    {
                                        direction = candidate;
                                        break;
                                    }
                                }
                            });
        ASSERT_ENSURE(direction_count > 0, ConfigValidationFailed, "LatticeDefs",
                      "unknown lattice tag " + std::to_string(static_cast<int>(tag)));
        return direction;
    }

    inline int lattice_opposite_direction(LatticeTag tag, int direction)
    {
        int opposite = -1;
        int direction_count = 0;
        dispatch_by_lattice(tag,
                            [&](auto lattice_type_tag)
                            {
                                using lattice_type = typename decltype(lattice_type_tag)::type;
                                direction_count = lattice_type::Q;
                                if (direction >= 0 && direction < lattice_type::Q)
                                    opposite = lattice_type::opp[direction];
                            });
        ASSERT_ENSURE(direction_count > 0, ConfigValidationFailed, "LatticeDefs",
                      "unknown lattice tag " + std::to_string(static_cast<int>(tag)));
        ASSERT_ENSURE(direction >= 0 && direction < direction_count, ConfigValidationFailed,
                      "LatticeDefs",
                      "direction " + std::to_string(direction) +
                          " is outside the lattice direction table [0, " +
                          std::to_string(direction_count) + ")");
        return opposite;
    }

} // namespace opencal

// cleanup internal macros
#undef OPENCAL_FOR_EACH_LATTICE
