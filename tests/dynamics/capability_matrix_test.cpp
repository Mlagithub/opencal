// ============================================================================
//  capability_matrix_test.cpp — independently enumerated legality matrix
// ============================================================================
//
//  The expectations below are written out literally instead of being derived
//  from `capability_table.hpp`.  Deriving them from the same header would only
//  prove that the header is self-consistent; hard-coded expectations also
//  catch a wrong row in the table and a registry that stops following it.

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace opencal
{
    namespace
    {

        using dynamics::moment_collision_registry;
        using dynamics::pdf_collision_registry;
        using dynamics::validate_physics;

        const std::vector<std::string> kAllDynamics = {
            "BGK", "MRT", "TRT", "Regularized", "Cumulant", "CentralMoment", "Smagorinsky", "Wale"};
        const std::vector<std::string> kBaseRules = {"BGK",         "MRT",      "TRT",
                                                     "Regularized", "Cumulant", "CentralMoment"};
        const std::vector<std::string> kSgsWrappers = {"Smagorinsky", "Wale"};
        const std::vector<LatticeTag> kFluidLattices = {LatticeTag::D2Q9, LatticeTag::D3Q19,
                                                        LatticeTag::D3Q27};

        bool accepts(RepresentationKind representation, LatticeTag lattice,
                     const std::string &dynamics, const std::string &sgs, BackendKind backend)
        {
            try
            {
                validate_physics(representation, lattice, dynamics, sgs, backend);
                return true;
            }
            catch (const std::invalid_argument &)
            {
                return false;
            }
        }

        std::string rejection(RepresentationKind representation, LatticeTag lattice,
                              const std::string &dynamics, const std::string &sgs,
                              BackendKind backend)
        {
            try
            {
                validate_physics(representation, lattice, dynamics, sgs, backend);
            }
            catch (const std::invalid_argument &error)
            {
                return error.what();
            }
            return {};
        }

        // The PDF path implements every rule on D2Q9/D3Q19.  On D3Q27 only the six
        // base rules exist; the LES wrappers and their aliases stop at D3Q19.
        bool pdf_rule_implemented(LatticeTag lattice, const std::string &dynamics)
        {
            if (dynamics == "Smagorinsky" || dynamics == "Wale")
                return lattice != LatticeTag::D3Q27;
            return true;
        }

        // The moment path has BGK and CentralMoment everywhere; the cumulant closed
        // form is 3D-only.  The Smagorinsky/Wale aliases fold into BGK plus a
        // wrapper, and the Moment path supports that wrapper on every lattice.
        bool moment_rule_implemented(LatticeTag lattice, const std::string &dynamics)
        {
            if (dynamics == "Smagorinsky" || dynamics == "Wale")
                return true;
            if (dynamics == "BGK" || dynamics == "CentralMoment")
                return true;
            if (dynamics == "Cumulant")
                return lattice != LatticeTag::D2Q9;
            return false;
        }

        // The moment collision registry only keys the base rules; the aliases resolve
        // through validation to BGK plus a wrapper instead of being registry names.
        bool moment_rule_registered(LatticeTag lattice, const std::string &dynamics)
        {
            if (dynamics == "BGK" || dynamics == "CentralMoment")
                return true;
            if (dynamics == "Cumulant")
                return lattice != LatticeTag::D2Q9;
            return false;
        }

        // PDF LES wrappers exist on D2Q9/D3Q19 only and wrap the six base rules.
        bool sgs_layered_on(const std::string &base, LatticeTag lattice)
        {
            return lattice != LatticeTag::D3Q27 &&
                   std::find(kBaseRules.begin(), kBaseRules.end(), base) != kBaseRules.end();
        }

        // Moment LES wrappers layer on the three Moment base rules and follow the
        // base rule's Moment lattice availability (Cumulant is 3D-only there).
        bool moment_sgs_layered_on(const std::string &base, LatticeTag lattice)
        {
            if (base == "BGK" || base == "CentralMoment")
                return true;
            if (base == "Cumulant")
                return lattice != LatticeTag::D2Q9;
            return false;
        }

        std::set<std::string> expected_pdf_keys(LatticeTag lattice)
        {
            std::set<std::string> expected;
            for (const std::string &rule : kAllDynamics)
                if (pdf_rule_implemented(lattice, rule))
                    expected.insert(rule);
            for (const std::string &base : kBaseRules)
                for (const std::string &wrapper : kSgsWrappers)
                    if (sgs_layered_on(base, lattice))
                        expected.insert(base + "+" + wrapper);
            // PhaseMRT is a multiphase composition chosen by the model, not a
            // user-facing Dynamics value, so it has no capability row.
            if (lattice == LatticeTag::D2Q9)
                expected.insert("PhaseMRT");
            return expected;
        }

        std::set<std::string> expected_moment_keys(LatticeTag lattice)
        {
            std::set<std::string> expected;
            for (const std::string &rule : kAllDynamics)
                if (moment_rule_registered(lattice, rule))
                    expected.insert(rule);
            return expected;
        }

        template <typename Registry> std::set<std::string> key_set(const Registry &registry)
        {
            const std::vector<std::string> keys = registry.keys();
            return {keys.begin(), keys.end()};
        }

        void expect_same_keys(const std::set<std::string> &actual,
                              const std::set<std::string> &expected, const std::string &label)
        {
            EXPECT_EQ(actual.size(), expected.size()) << label;
            for (const std::string &key : expected)
                EXPECT_TRUE(actual.count(key) == 1) << label << " missing '" << key << "'";
            for (const std::string &key : actual)
                EXPECT_TRUE(expected.count(key) == 1) << label << " unexpected '" << key << "'";
        }

        TEST(CapabilityMatrix, PdfDynamicsAcrossEveryLattice)
        {
            for (LatticeTag lattice : kFluidLattices)
            {
                for (const std::string &rule : kAllDynamics)
                {
                    EXPECT_EQ(accepts(RepresentationKind::Pdf, lattice, rule, "None",
                                      BackendKind::CpuSerial),
                              pdf_rule_implemented(lattice, rule))
                        << "Pdf " << std::string(lattice_name(lattice)) << " / " << rule;
                }
            }
        }

        TEST(CapabilityMatrix, MomentDynamicsAcrossEveryLattice)
        {
            for (LatticeTag lattice : kFluidLattices)
            {
                for (const std::string &rule : kAllDynamics)
                {
                    EXPECT_EQ(accepts(RepresentationKind::Moment, lattice, rule, "None",
                                      BackendKind::CpuSerial),
                              moment_rule_implemented(lattice, rule))
                        << "Moment " << std::string(lattice_name(lattice)) << " / " << rule;
                }
            }
        }

        TEST(CapabilityMatrix, SgsMatrixAcrossRulesAndLattices)
        {
            for (LatticeTag lattice : kFluidLattices)
            {
                for (const std::string &base : kBaseRules)
                {
                    for (const std::string &wrapper : kSgsWrappers)
                    {
                        EXPECT_EQ(accepts(RepresentationKind::Pdf, lattice, base, wrapper,
                                          BackendKind::CpuSerial),
                                  sgs_layered_on(base, lattice))
                            << "Pdf " << std::string(lattice_name(lattice)) << " / " << base
                            << " + " << wrapper;
                        EXPECT_EQ(accepts(RepresentationKind::Moment, lattice, base, wrapper,
                                          BackendKind::CpuSerial),
                                  moment_sgs_layered_on(base, lattice))
                            << "Moment " << std::string(lattice_name(lattice)) << " / " << base
                            << " + " << wrapper;
                        // The PDF GPU path has no LES wrapper.
                        EXPECT_FALSE(accepts(RepresentationKind::Pdf, lattice, base, wrapper,
                                             BackendKind::Cuda))
                            << "Cuda " << std::string(lattice_name(lattice)) << " / " << base
                            << " + " << wrapper;
                        // The Moment GPU path accepts BGK/CentralMoment with a wrapper;
                        // Cumulant stays CPU-only because it has no GPU kernel.
                        EXPECT_EQ(accepts(RepresentationKind::Moment, lattice, base, wrapper,
                                          BackendKind::Cuda),
                                  moment_sgs_layered_on(base, lattice) && base != "Cumulant")
                            << "Cuda " << std::string(lattice_name(lattice)) << " / " << base
                            << " + " << wrapper;
                    }
                }
            }
        }

        TEST(CapabilityMatrix, CompatibilityAliasesMatchBaseRulePlusSgs)
        {
            for (LatticeTag lattice : kFluidLattices)
            {
                for (const std::string &alias : kSgsWrappers)
                {
                    EXPECT_EQ(accepts(RepresentationKind::Pdf, lattice, alias, "None",
                                      BackendKind::CpuSerial),
                              lattice != LatticeTag::D3Q27)
                        << "alias " << alias << " on " << std::string(lattice_name(lattice));
                    EXPECT_TRUE(accepts(RepresentationKind::Moment, lattice, alias, "None",
                                        BackendKind::CpuSerial))
                        << "alias " << alias << " on " << std::string(lattice_name(lattice));
                    EXPECT_TRUE(accepts(RepresentationKind::Moment, lattice, alias, "None",
                                        BackendKind::Cuda))
                        << "cuda alias " << alias << " on " << std::string(lattice_name(lattice));
                }
            }
        }

        TEST(CapabilityMatrix, BackendMatrix)
        {
            for (BackendKind backend : {BackendKind::CpuSerial, BackendKind::CpuOmp})
            {
                EXPECT_TRUE(
                    accepts(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "None", backend));
                EXPECT_TRUE(
                    accepts(RepresentationKind::Moment, LatticeTag::D2Q9, "BGK", "None", backend));
            }
            EXPECT_TRUE(accepts(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "None",
                                BackendKind::Cuda));
            // Moment 的 BGK / CentralMoment 走设备内核，Cumulant 仍被拒绝。
            EXPECT_TRUE(accepts(RepresentationKind::Moment, LatticeTag::D2Q9, "BGK", "None",
                                BackendKind::Cuda));
            EXPECT_TRUE(accepts(RepresentationKind::Moment, LatticeTag::D3Q19, "CentralMoment",
                                "None", BackendKind::Cuda));
            EXPECT_FALSE(accepts(RepresentationKind::Moment, LatticeTag::D3Q19, "Cumulant", "None",
                                 BackendKind::Cuda));
            EXPECT_TRUE(accepts(RepresentationKind::Moment, LatticeTag::D3Q19, "BGK", "Smagorinsky",
                                BackendKind::Cuda));
            EXPECT_TRUE(accepts(RepresentationKind::Moment, LatticeTag::D3Q19, "CentralMoment",
                                "Wale", BackendKind::Cuda));
            EXPECT_FALSE(accepts(RepresentationKind::Moment, LatticeTag::D3Q19, "Cumulant",
                                 "Smagorinsky", BackendKind::Cuda));
            EXPECT_FALSE(accepts(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "Smagorinsky",
                                 BackendKind::Cuda));
            EXPECT_FALSE(accepts(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "None",
                                 static_cast<BackendKind>(99)));
        }

        TEST(CapabilityMatrix, RejectionsNameTheOffendingField)
        {
            EXPECT_NE(rejection(RepresentationKind::Pdf, LatticeTag::D2Q9, "Bogus", "None",
                                BackendKind::CpuSerial)
                          .find("Physics.Dynamics"),
                      std::string::npos);
            EXPECT_NE(rejection(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "Bogus",
                                BackendKind::CpuSerial)
                          .find("Physics.Sgs"),
                      std::string::npos);
            EXPECT_NE(rejection(RepresentationKind::Pdf, LatticeTag::D2Q5, "BGK", "None",
                                BackendKind::CpuSerial)
                          .find("Physics.Lattice"),
                      std::string::npos);
            EXPECT_NE(rejection(RepresentationKind::Moment, LatticeTag::D2Q9, "Cumulant", "None",
                                BackendKind::CpuSerial)
                          .find("Physics.Lattice"),
                      std::string::npos);
            EXPECT_NE(rejection(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "None",
                                static_cast<BackendKind>(99))
                          .find("Execution.Backend"),
                      std::string::npos);
            EXPECT_NE(rejection(RepresentationKind::Moment, LatticeTag::D3Q19, "Cumulant",
                                "Smagorinsky", BackendKind::Cuda)
                          .find("Physics.Dynamics"),
                      std::string::npos);
            EXPECT_NE(rejection(RepresentationKind::Moment, LatticeTag::D2Q9, "Cumulant", "Wale",
                                BackendKind::CpuSerial)
                          .find("Physics.Lattice"),
                      std::string::npos);
            EXPECT_NE(rejection(RepresentationKind::Pdf, LatticeTag::D3Q27, "BGK", "Smagorinsky",
                                BackendKind::CpuSerial)
                          .find("Physics.Sgs"),
                      std::string::npos);
        }

        TEST(CapabilityMatrix, PdfRegistryKeySetMatchesTheMatrix)
        {
            expect_same_keys(key_set(pdf_collision_registry<core::lattice::D2Q9>()),
                             expected_pdf_keys(LatticeTag::D2Q9), "pdf/D2Q9");
            expect_same_keys(key_set(pdf_collision_registry<core::lattice::D3Q19>()),
                             expected_pdf_keys(LatticeTag::D3Q19), "pdf/D3Q19");
            expect_same_keys(key_set(pdf_collision_registry<core::lattice::D3Q27>()),
                             expected_pdf_keys(LatticeTag::D3Q27), "pdf/D3Q27");
        }

        TEST(CapabilityMatrix, MomentRegistryKeySetMatchesTheMatrix)
        {
            using NoSgs = dynamics::relaxation::NoSgs;
            expect_same_keys(key_set(moment_collision_registry<core::lattice::D2Q9, core::real_t,
                                                               core::real_t, NoSgs, false>()),
                             expected_moment_keys(LatticeTag::D2Q9), "moment/D2Q9");
            expect_same_keys(key_set(moment_collision_registry<core::lattice::D3Q19, core::real_t,
                                                               core::real_t, NoSgs, false>()),
                             expected_moment_keys(LatticeTag::D3Q19), "moment/D3Q19");
            expect_same_keys(key_set(moment_collision_registry<core::lattice::D3Q27, core::real_t,
                                                               core::real_t, NoSgs, false>()),
                             expected_moment_keys(LatticeTag::D3Q27), "moment/D3Q27");
        }

        TEST(CapabilityMatrix, EveryRegisteredKeyIsAcceptedByValidation)
        {
            auto check_pdf = [](LatticeTag lattice, const std::set<std::string> &keys)
            {
                for (const std::string &key : keys)
                {
                    if (key == "PhaseMRT")
                        continue;
                    const std::size_t plus = key.find('+');
                    const std::string rule = key.substr(0, plus);
                    const std::string sgs =
                        plus == std::string::npos ? "None" : key.substr(plus + 1);
                    EXPECT_TRUE(accepts(RepresentationKind::Pdf, lattice, rule, sgs,
                                        BackendKind::CpuSerial))
                        << key << " on " << std::string(lattice_name(lattice));
                }
            };
            check_pdf(LatticeTag::D2Q9, key_set(pdf_collision_registry<core::lattice::D2Q9>()));
            check_pdf(LatticeTag::D3Q19, key_set(pdf_collision_registry<core::lattice::D3Q19>()));
            check_pdf(LatticeTag::D3Q27, key_set(pdf_collision_registry<core::lattice::D3Q27>()));

            using NoSgs = dynamics::relaxation::NoSgs;
            auto check_moment = [](LatticeTag lattice, const std::set<std::string> &keys)
            {
                for (const std::string &key : keys)
                {
                    EXPECT_EQ(key.find('+'), std::string::npos) << key;
                    EXPECT_TRUE(accepts(RepresentationKind::Moment, lattice, key, "None",
                                        BackendKind::CpuSerial))
                        << key << " on " << std::string(lattice_name(lattice));
                }
            };
            check_moment(LatticeTag::D2Q9,
                         key_set(moment_collision_registry<core::lattice::D2Q9, core::real_t,
                                                           core::real_t, NoSgs, false>()));
            check_moment(LatticeTag::D3Q19,
                         key_set(moment_collision_registry<core::lattice::D3Q19, core::real_t,
                                                           core::real_t, NoSgs, false>()));
            check_moment(LatticeTag::D3Q27,
                         key_set(moment_collision_registry<core::lattice::D3Q27, core::real_t,
                                                           core::real_t, NoSgs, false>()));
        }

        TEST(CapabilityMatrix, RegistryDoesNotOfferSgsForRulesThatDenyIt)
        {
            const auto &d2q9 = pdf_collision_registry<core::lattice::D2Q9>();
            const auto &d3q19 = pdf_collision_registry<core::lattice::D3Q19>();
            const auto &d3q27 = pdf_collision_registry<core::lattice::D3Q27>();

            for (const dynamics::RuleInfo &rule : dynamics::kRuleTable)
            {
                const std::string smag = std::string(rule.name) + "+Smagorinsky";
                const std::string wale = std::string(rule.name) + "+Wale";
                if (d2q9.contains(smag) || d2q9.contains(wale) || d3q19.contains(smag) ||
                    d3q19.contains(wale) || d3q27.contains(smag) || d3q27.contains(wale))
                {
                    EXPECT_TRUE(rule.supports_sgs) << rule.name;
                }
            }
        }

        struct MacroBuffers
        {
            core::real_t rho = 1;
            core::real_t ux = 0;
            core::real_t uy = 0;
            core::real_t uz = 0;

            representation::pdf::MacroView view()
            {
                return representation::pdf::MacroView(&rho, &ux, &uy, &uz, 1);
            }
        };

        template <typename Lattice> void expect_alias_equals_composition(const std::string &alias)
        {
            MacroBuffers buffers;
            representation::pdf::MacroView macro = buffers.view();
            const auto &registry = pdf_collision_registry<Lattice>();

            auto aliased = registry.create(alias, macro, core::real_t(1.0));
            auto composed = registry.create("BGK+" + alias, macro, core::real_t(1.0));
            EXPECT_EQ(typeid(*aliased), typeid(*composed))
                << alias << " on " << std::string(lattice_name(lattice_tag_of<Lattice>));
        }

        TEST(CapabilityMatrix, AliasResolvesToTheSameOperatorAsBaseRulePlusSgs)
        {
            expect_alias_equals_composition<core::lattice::D2Q9>("Smagorinsky");
            expect_alias_equals_composition<core::lattice::D2Q9>("Wale");
            expect_alias_equals_composition<core::lattice::D3Q19>("Smagorinsky");
            expect_alias_equals_composition<core::lattice::D3Q19>("Wale");
        }

        TEST(CapabilityMatrix, RemovedNamesLeaveNoRegistryEntry)
        {
            EXPECT_FALSE(
                pdf_collision_registry<core::lattice::D2Q9>().contains(std::string("ZCS_Guo")));
            EXPECT_FALSE(
                pdf_collision_registry<core::lattice::D3Q19>().contains(std::string("ZCS_Guo")));
            EXPECT_FALSE(
                pdf_collision_registry<core::lattice::D3Q27>().contains(std::string("ZCS_Guo")));
        }

    } // namespace
} // namespace opencal
