#pragma once
// ============================================================================
//  registered_models.hpp — PDF collision registry and scheme factories
// ============================================================================
//
//  Selection of a collision rule is a cold-path lookup: the registry maps a
//  configuration name to the PDF collision operator implementation, and the
//  factory wraps that operator in the pull scheme.  The scheme therefore holds
//  only the type-erased operator interface; no dynamics subclass is registered.
//
//  Rule availability is read from `capability_table.hpp`; the registry never
//  keeps a second lattice/SGS list of its own.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/pdf/regularized_collision.hpp>
#include <OpenCAL/dynamics/collision_registry.hpp>
#include <OpenCAL/dynamics/combinator/add_sgs.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential_source.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/scalar_bgk_collision.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/dynamics/transform/central_moment_transform.hpp>
#include <OpenCAL/dynamics/transform/cumulant_transform.hpp>
#include <OpenCAL/dynamics/transform/mrt_transform.hpp>
#include <OpenCAL/dynamics/transform/phase_mrt_transform.hpp>
#include <OpenCAL/dynamics/transform/trt_transform.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <any>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace opencal::dynamics
{

    // ── Collision compositions ──────────────────────────────────────────────
    //
    //  A base collision is the operator that sits inside ComposedCollision.  SGS
    //  is applied to that base operator before the composition is built, so the
    //  force source (when present) still wraps the SGS-modified relaxation time.

    template <typename Lattice>
    using BgkSource = AddSource<BgkCollision<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using BgkGuoCollision = ComposedCollision<Lattice, BgkSource<Lattice>>;

    template <typename Lattice>
    using MrtBase = LiftToMomentSpace<BgkCollision<Lattice>, MrtTransform<Lattice>>;

    template <typename Lattice> using MrtCollision = ComposedCollision<Lattice, MrtBase<Lattice>>;

    template <typename Lattice>
    using TrtBase = LiftToMomentSpace<BgkCollision<Lattice>, TrtTransform<Lattice>>;

    template <typename Lattice> using TrtCollision = ComposedCollision<Lattice, TrtBase<Lattice>>;

    template <typename Lattice>
    using RegularizedCollisionComposition =
        ComposedCollision<Lattice, RegularizedCollision<Lattice>>;

    template <typename Lattice>
    using CumulantBase = LiftToMomentSpace<BgkCollision<Lattice>, CumulantTransform<Lattice>>;

    template <typename Lattice>
    using CumulantCollision = ComposedCollision<Lattice, CumulantBase<Lattice>>;

    template <typename Lattice>
    using CentralMomentBase =
        LiftToMomentSpace<BgkCollision<Lattice>, CentralMomentTransform<Lattice>>;

    template <typename Lattice>
    using CentralMomentCollision = ComposedCollision<Lattice, CentralMomentBase<Lattice>>;

    // Every distribution-space collision reads its body force through the same
    // Guo source, so a force is handled identically regardless of the relaxation
    // rule underneath it.
    template <typename Lattice>
    using MrtForce = AddSource<MrtBase<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using TrtForce = AddSource<TrtBase<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using RegularizedForce = AddSource<RegularizedCollision<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using CumulantForce = AddSource<CumulantBase<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice>
    using CentralMomentForce = AddSource<CentralMomentBase<Lattice>, GuoForce<Lattice>, Lattice>;

    template <typename Lattice, typename Sgs>
    using BgkSgsCollision = ComposedCollision<Lattice, AddSGS<BgkSource<Lattice>, Sgs, Lattice>>;

    template <typename Lattice>
    using SmagorinskyCollision = BgkSgsCollision<Lattice, SmagorinskySgs>;

    template <typename Lattice> using WaleCollision = BgkSgsCollision<Lattice, WaleSgs>;

    template <typename Lattice>
    using PhaseMrtCollision =
        ComposedCollision<Lattice,
                          LiftToMomentSpace<BgkCollision<Lattice>, PhaseMrtTransform<Lattice>>>;

} // namespace opencal::dynamics
