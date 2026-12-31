#pragma once

// Single source of truth for collision-rule capabilities and device mirrors.
//
// Fields:
//   name, pdf, moment, d2q9, d3q19, d3q27,
//   supports_sgs, supports_force, moment_d2q9, device_mirror
#define OPENCAL_COLLISION_RULES(X)                                                                 \
    X("BGK", true, true, true, true, true, true, true, true, true)                                 \
    X("MRT", true, false, true, true, true, true, true, true, true)                                \
    X("TRT", true, false, true, true, true, true, true, true, true)                                \
    X("Regularized", true, false, true, true, true, true, true, true, true)                        \
    X("Cumulant", true, true, true, true, true, true, true, false, true)                           \
    X("CentralMoment", true, true, true, true, true, true, true, true, true)                       \
    X("Smagorinsky", true, false, true, true, false, false, true, true, true)                      \
    X("Wale", true, false, true, true, false, false, true, true, true)

// Single source of truth for GPU composed collision kernel instantiations.
//
// Fields: (lattice_type, collision_expr)
// Every entry must appear here once so explicit instantiations and registry
// hooks stay aligned.
#define OPENCAL_GPU_COLLISION_INSTANTIATIONS(X)                                                    \
    X(core::lattice::D2Q5, opencal::dynamics::BgkCollision<core::lattice::D2Q5>)                   \
    X(core::lattice::D3Q7, opencal::dynamics::BgkCollision<core::lattice::D3Q7>)                   \
    X(core::lattice::D2Q9, AddSource<BgkCollision<core::lattice::D2Q9>,                            \
                                     GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>)          \
    X(core::lattice::D3Q19, AddSource<BgkCollision<core::lattice::D3Q19>,                          \
                                      GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>)       \
    X(core::lattice::D3Q27, AddSource<BgkCollision<core::lattice::D3Q27>,                          \
                                      GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>)       \
    X(core::lattice::D2Q9, AddSGS<AddSource<BgkCollision<core::lattice::D2Q9>,                     \
                                            GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>,   \
                                  SmagorinskySgs, core::lattice::D2Q9>)                            \
    X(core::lattice::D3Q19,                                                                        \
      AddSGS<AddSource<BgkCollision<core::lattice::D3Q19>, GuoForce<core::lattice::D3Q19>,         \
                       core::lattice::D3Q19>,                                                      \
             SmagorinskySgs, core::lattice::D3Q19>)                                                \
    X(core::lattice::D3Q27,                                                                        \
      AddSGS<AddSource<BgkCollision<core::lattice::D3Q27>, GuoForce<core::lattice::D3Q27>,         \
                       core::lattice::D3Q27>,                                                      \
             SmagorinskySgs, core::lattice::D3Q27>)                                                \
    X(core::lattice::D2Q9, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>,          \
                                                       MrtTransform<core::lattice::D2Q9>>,         \
                                     GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>)          \
    X(core::lattice::D3Q19, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>,        \
                                                        MrtTransform<core::lattice::D3Q19>>,       \
                                      GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>)       \
    X(core::lattice::D3Q27, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>,        \
                                                        MrtTransform<core::lattice::D3Q27>>,       \
                                      GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>)       \
    X(core::lattice::D2Q9, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>,          \
                                                       TrtTransform<core::lattice::D2Q9>>,         \
                                     GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>)          \
    X(core::lattice::D3Q19, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>,        \
                                                        TrtTransform<core::lattice::D3Q19>>,       \
                                      GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>)       \
    X(core::lattice::D3Q27, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>,        \
                                                        TrtTransform<core::lattice::D3Q27>>,       \
                                      GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>)       \
    X(core::lattice::D2Q9,                                                                         \
      AddSource<                                                                                   \
          LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>,                                     \
                            CentralMomentTransform<core::lattice::D2Q9>>,                          \
          GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>)                                     \
    X(core::lattice::D3Q19,                                                                        \
      AddSource<                                                                                   \
          LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>,                                    \
                            CentralMomentTransform<core::lattice::D3Q19>>,                         \
          GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>)                                   \
    X(core::lattice::D3Q27,                                                                        \
      AddSource<                                                                                   \
          LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>,                                    \
                            CentralMomentTransform<core::lattice::D3Q27>>,                         \
          GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>)                                   \
    X(core::lattice::D2Q9, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>,          \
                                                       CumulantTransform<core::lattice::D2Q9>>,    \
                                     GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>)          \
    X(core::lattice::D3Q19, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>,        \
                                                        CumulantTransform<core::lattice::D3Q19>>,  \
                                      GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>)       \
    X(core::lattice::D3Q27, AddSource<LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>,        \
                                                        CumulantTransform<core::lattice::D3Q27>>,  \
                                      GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>)       \
    X(core::lattice::D2Q9, AddSource<RegularizedCollision<core::lattice::D2Q9>,                    \
                                     GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>)          \
    X(core::lattice::D3Q19, AddSource<RegularizedCollision<core::lattice::D3Q19>,                  \
                                      GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>)       \
    X(core::lattice::D3Q27, AddSource<RegularizedCollision<core::lattice::D3Q27>,                  \
                                      GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>)       \
    X(core::lattice::D2Q9, AddSGS<AddSource<BgkCollision<core::lattice::D2Q9>,                     \
                                            GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>,   \
                                  WaleSgs, core::lattice::D2Q9>)                                   \
    X(core::lattice::D3Q19,                                                                        \
      AddSGS<AddSource<BgkCollision<core::lattice::D3Q19>, GuoForce<core::lattice::D3Q19>,         \
                       core::lattice::D3Q19>,                                                      \
             WaleSgs, core::lattice::D3Q19>)                                                       \
    X(core::lattice::D3Q27,                                                                        \
      AddSGS<AddSource<BgkCollision<core::lattice::D3Q27>, GuoForce<core::lattice::D3Q27>,         \
                       core::lattice::D3Q27>,                                                      \
             WaleSgs, core::lattice::D3Q27>)

// Single source of truth for GPU collision registry entries.
//
// Fields: (rule_name, lattice_tag, unique_id, param_type, collision_expr...)
// Keeping collision_expr last lets callers capture template commas via __VA_ARGS__.
#define OPENCAL_GPU_COLLISION_REGISTRATIONS(X)                                                     \
    X("BGK", D2Q5, bgk_d2q5_c, Bgk, OC::BgkCollision<OL::D2Q5>)                                    \
    X("BGK", D3Q7, bgk_d3q7_c, Bgk, OC::BgkCollision<OL::D3Q7>)                                    \
    X("BGK", D2Q9, bgk_d2q9_c, Bgk,                                                                \
      OC::AddSource<OC::BgkCollision<OL::D2Q9>, OC::GuoForce<OL::D2Q9>, OL::D2Q9>)                 \
    X("BGK", D3Q19, bgk_d3q19_c, Bgk,                                                              \
      OC::AddSource<OC::BgkCollision<OL::D3Q19>, OC::GuoForce<OL::D3Q19>, OL::D3Q19>)              \
    X("BGK", D3Q27, bgk_d3q27_c, Bgk,                                                              \
      OC::AddSource<OC::BgkCollision<OL::D3Q27>, OC::GuoForce<OL::D3Q27>, OL::D3Q27>)              \
    X("MRT", D2Q9, mrt_d2q9_c, Mrt,                                                                \
      OC::AddSource<OC::LiftToMomentSpace<OC::BgkCollision<OL::D2Q9>, OC::MrtTransform<OL::D2Q9>>, \
                    OC::GuoForce<OL::D2Q9>, OL::D2Q9>)                                             \
    X("MRT", D3Q19, mrt_d3q19_c, Mrt,                                                              \
      OC::AddSource<                                                                               \
          OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q19>, OC::MrtTransform<OL::D3Q19>>,         \
          OC::GuoForce<OL::D3Q19>, OL::D3Q19>)                                                     \
    X("MRT", D3Q27, mrt_d3q27_c, Mrt,                                                              \
      OC::AddSource<                                                                               \
          OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q27>, OC::MrtTransform<OL::D3Q27>>,         \
          OC::GuoForce<OL::D3Q27>, OL::D3Q27>)                                                     \
    X("TRT", D2Q9, trt_d2q9_c, Trt,                                                                \
      OC::AddSource<OC::LiftToMomentSpace<OC::BgkCollision<OL::D2Q9>, OC::TrtTransform<OL::D2Q9>>, \
                    OC::GuoForce<OL::D2Q9>, OL::D2Q9>)                                             \
    X("TRT", D3Q19, trt_d3q19_c, Trt,                                                              \
      OC::AddSource<                                                                               \
          OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q19>, OC::TrtTransform<OL::D3Q19>>,         \
          OC::GuoForce<OL::D3Q19>, OL::D3Q19>)                                                     \
    X("TRT", D3Q27, trt_d3q27_c, Trt,                                                              \
      OC::AddSource<                                                                               \
          OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q27>, OC::TrtTransform<OL::D3Q27>>,         \
          OC::GuoForce<OL::D3Q27>, OL::D3Q27>)                                                     \
    X("Regularized", D2Q9, regularized_d2q9_c, Bgk,                                                \
      OC::AddSource<OC::RegularizedCollision<OL::D2Q9>, OC::GuoForce<OL::D2Q9>, OL::D2Q9>)         \
    X("Regularized", D3Q19, regularized_d3q19_c, Bgk,                                              \
      OC::AddSource<OC::RegularizedCollision<OL::D3Q19>, OC::GuoForce<OL::D3Q19>, OL::D3Q19>)      \
    X("Regularized", D3Q27, regularized_d3q27_c, Bgk,                                              \
      OC::AddSource<OC::RegularizedCollision<OL::D3Q27>, OC::GuoForce<OL::D3Q27>, OL::D3Q27>)      \
    X("Smagorinsky", D2Q9, smag_d2q9_c, Bgk,                                                       \
      OC::AddSGS<OC::AddSource<OC::BgkCollision<OL::D2Q9>, OC::GuoForce<OL::D2Q9>, OL::D2Q9>,      \
                 OC::SmagorinskySgs, OL::D2Q9>)                                                    \
    X("Smagorinsky", D3Q19, smag_d3q19_c, Bgk,                                                     \
      OC::AddSGS<OC::AddSource<OC::BgkCollision<OL::D3Q19>, OC::GuoForce<OL::D3Q19>, OL::D3Q19>,   \
                 OC::SmagorinskySgs, OL::D3Q19>)                                                   \
    X("Smagorinsky", D3Q27, smag_d3q27_c, Bgk,                                                     \
      OC::AddSGS<OC::AddSource<OC::BgkCollision<OL::D3Q27>, OC::GuoForce<OL::D3Q27>, OL::D3Q27>,   \
                 OC::SmagorinskySgs, OL::D3Q27>)                                                   \
    X("Wale", D2Q9, wale_d2q9_c, Bgk,                                                              \
      OC::AddSGS<OC::AddSource<OC::BgkCollision<OL::D2Q9>, OC::GuoForce<OL::D2Q9>, OL::D2Q9>,      \
                 OC::WaleSgs, OL::D2Q9>)                                                           \
    X("Wale", D3Q19, wale_d3q19_c, Bgk,                                                            \
      OC::AddSGS<OC::AddSource<OC::BgkCollision<OL::D3Q19>, OC::GuoForce<OL::D3Q19>, OL::D3Q19>,   \
                 OC::WaleSgs, OL::D3Q19>)                                                          \
    X("Wale", D3Q27, wale_d3q27_c, Bgk,                                                            \
      OC::AddSGS<OC::AddSource<OC::BgkCollision<OL::D3Q27>, OC::GuoForce<OL::D3Q27>, OL::D3Q27>,   \
                 OC::WaleSgs, OL::D3Q27>)                                                          \
    X("Cumulant", D2Q9, cumulant_d2q9_c, Cumulant,                                                 \
      OC::AddSource<                                                                               \
          OC::LiftToMomentSpace<OC::BgkCollision<OL::D2Q9>, OC::CumulantTransform<OL::D2Q9>>,      \
          OC::GuoForce<OL::D2Q9>, OL::D2Q9>)                                                       \
    X("Cumulant", D3Q19, cumulant_d3q19_c, Cumulant,                                               \
      OC::AddSource<                                                                               \
          OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q19>, OC::CumulantTransform<OL::D3Q19>>,    \
          OC::GuoForce<OL::D3Q19>, OL::D3Q19>)                                                     \
    X("Cumulant", D3Q27, cumulant_d3q27_c, Cumulant,                                               \
      OC::AddSource<                                                                               \
          OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q27>, OC::CumulantTransform<OL::D3Q27>>,    \
          OC::GuoForce<OL::D3Q27>, OL::D3Q27>)                                                     \
    X("CentralMoment", D2Q9, cm_d2q9_c, Bgk,                                                       \
      OC::AddSource<                                                                               \
          OC::LiftToMomentSpace<OC::BgkCollision<OL::D2Q9>, OC::CentralMomentTransform<OL::D2Q9>>, \
          OC::GuoForce<OL::D2Q9>, OL::D2Q9>)                                                       \
    X("CentralMoment", D3Q19, cm_d3q19_c, Bgk,                                                     \
      OC::AddSource<OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q19>,                             \
                                          OC::CentralMomentTransform<OL::D3Q19>>,                  \
                    OC::GuoForce<OL::D3Q19>, OL::D3Q19>)                                           \
    X("CentralMoment", D3Q27, cm_d3q27_c, Bgk,                                                     \
      OC::AddSource<OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q27>,                             \
                                          OC::CentralMomentTransform<OL::D3Q27>>,                  \
                    OC::GuoForce<OL::D3Q27>, OL::D3Q27>)
