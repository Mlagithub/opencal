#pragma once
// ============================================================================
//  block_domain_extras.hpp — Cartesian ↔ lattice-direction mapping helpers
// ============================================================================

#include <OpenCAL/core/types.hpp>

#include <vector>

namespace opencal::domain {

// ============================================================================
//  CartOffset — simple Cartesian offset triple
// ============================================================================

struct CartOffset { int dx = 0, dy = 0, dz = 0; };

// ============================================================================
//  lattice_dir_to_cartesian  —  LBM velocity direction → Cartesian offset
// ============================================================================
//
//  Maps D3Q27 direction indices (0..26) to their Cartesian offsets.
//  Direction encoding follows the standard convention:
//    0: rest (0,0,0), 1-6: faces, 7-18: edges, 19-26: corners.
//  Directions unused by smaller lattices (D2Q9, D3Q19) are never queried.

inline CartOffset lattice_dir_to_cartesian(int dir)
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

// ============================================================================
//  cartesian_offset_to_dirs  —  Cartesian offset → LBM velocity direction(s)
// ============================================================================

inline std::vector<int> cartesian_offset_to_dirs(int dx, int dy, int dz)
{
    // We return direction indices for the full D3Q27 velocity set.
    // The ordering follows the standard LBM convention:
    //
    //   0:  rest       ( 0, 0, 0)
    //   1-6:   face     (±1,0,0), (0,±1,0), (0,0,±1)
    //   7-18:  edge     (±1,±1,0), (±1,0,±1), (0,±1,±1)
    //   19-26: corner   (±1,±1,±1)
    //
    // Face neighbours:
    if (dx == +1 && dy ==  0 && dz ==  0) return {1};
    if (dx == -1 && dy ==  0 && dz ==  0) return {2};
    if (dx ==  0 && dy == +1 && dz ==  0) return {3};
    if (dx ==  0 && dy == -1 && dz ==  0) return {4};
    if (dx ==  0 && dy ==  0 && dz == +1) return {5};
    if (dx ==  0 && dy ==  0 && dz == -1) return {6};

    // Edge neighbours:
    if (dx == +1 && dy == +1 && dz ==  0) return {7};
    if (dx == -1 && dy == -1 && dz ==  0) return {8};
    if (dx == +1 && dy == -1 && dz ==  0) return {9};
    if (dx == -1 && dy == +1 && dz ==  0) return {10};
    if (dx == +1 && dy ==  0 && dz == +1) return {11};
    if (dx == -1 && dy ==  0 && dz == -1) return {12};
    if (dx == +1 && dy ==  0 && dz == -1) return {13};
    if (dx == -1 && dy ==  0 && dz == +1) return {14};
    if (dx ==  0 && dy == +1 && dz == +1) return {15};
    if (dx ==  0 && dy == -1 && dz == -1) return {16};
    if (dx ==  0 && dy == +1 && dz == -1) return {17};
    if (dx ==  0 && dy == -1 && dz == +1) return {18};

    // Corner neighbours:
    if (dx == +1 && dy == +1 && dz == +1) return {19};
    if (dx == -1 && dy == -1 && dz == -1) return {20};
    if (dx == +1 && dy == -1 && dz == +1) return {21};
    if (dx == -1 && dy == +1 && dz == -1) return {22};
    if (dx == +1 && dy == +1 && dz == -1) return {23};
    if (dx == -1 && dy == -1 && dz == +1) return {24};
    if (dx == +1 && dy == -1 && dz == -1) return {25};
    if (dx == -1 && dy == +1 && dz == +1) return {26};

    return {};  // rest particle or unknown offset
}

} // namespace opencal::domain
