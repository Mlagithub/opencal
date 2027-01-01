#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>

#include <gtest/gtest.h>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_collision_registry.hpp>
#endif

#include <stdexcept>
#include <string>

namespace opencal
{
    namespace
    {

        using dynamics::rule_supports;
        using dynamics::RuleInfo;
        using dynamics::validate_physics;

        template <typename F> std::string invalid_message(F &&f)
        {
            try
            {
                f();
            }
            catch (const std::invalid_argument &error)
            {
                return error.what();
            }
            return {};
        }

#define EXPECT_REJECTED(rep, lattice, dyn, sgs, backend, field)                                    \
    do                                                                                             \
    {                                                                                              \
        const std::string message =                                                                \
            invalid_message([&] { validate_physics(rep, lattice, dyn, sgs, backend); });           \
        EXPECT_FALSE(message.empty());                                                             \
        EXPECT_NE(message.find(field), std::string::npos) << message;                              \
    } while (false)

        TEST(CapabilityTable, LegalCombinationsPass)
        {
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK",
                                             "None", BackendKind::CpuSerial));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Pdf, LatticeTag::D3Q27,
                                             "CentralMoment", "None", BackendKind::CpuSerial));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Pdf, LatticeTag::D3Q19, "BGK",
                                             "Smagorinsky", BackendKind::CpuOmp));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D2Q9, "BGK",
                                             "None", BackendKind::CpuSerial));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q27,
                                             "Cumulant", "None", BackendKind::CpuOmp));
            // Compatibility aliases are Dynamics = BGK plus the matching wrapper.
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Pdf, LatticeTag::D2Q9,
                                             "Smagorinsky", "None", BackendKind::CpuSerial));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Pdf, LatticeTag::D3Q19, "Wale",
                                             "None", BackendKind::CpuSerial));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q19,
                                             "Smagorinsky", "None", BackendKind::CpuSerial));
            // The Moment representation supports an SGS wrapper on every base rule
            // that has a Moment implementation.
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D2Q9, "BGK",
                                             "Smagorinsky", BackendKind::CpuSerial));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q27,
                                             "CentralMoment", "Wale", BackendKind::CpuOmp));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q19,
                                             "Cumulant", "Smagorinsky", BackendKind::CpuSerial));
            // CUDA Moment supports BGK/CentralMoment with or without an SGS wrapper.
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q19, "BGK",
                                             "Smagorinsky", BackendKind::Cuda));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q27,
                                             "CentralMoment", "Wale", BackendKind::Cuda));
        }

        TEST(CapabilityTable, IllegalCombinationsReportFieldName)
        {
            EXPECT_REJECTED(RepresentationKind::Pdf, LatticeTag::D2Q9, "Unknown", "None",
                            BackendKind::CpuSerial, "Physics.Dynamics");
            EXPECT_REJECTED(RepresentationKind::Moment, LatticeTag::D3Q19, "MRT", "None",
                            BackendKind::CpuSerial, "Physics.Dynamics");
            EXPECT_REJECTED(RepresentationKind::Moment, LatticeTag::D3Q19, "MRT", "Smagorinsky",
                            BackendKind::CpuSerial, "Physics.Dynamics");
            EXPECT_REJECTED(RepresentationKind::Moment, LatticeTag::D2Q9, "Cumulant", "Wale",
                            BackendKind::CpuSerial, "Physics.Lattice");
            // CUDA Moment supports BGK, CentralMoment, and Cumulant.
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q19, "BGK",
                                             "None", BackendKind::Cuda));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q19,
                                             "CentralMoment", "None", BackendKind::Cuda));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q19,
                                             "Cumulant", "None", BackendKind::Cuda));
            EXPECT_NO_THROW(validate_physics(RepresentationKind::Moment, LatticeTag::D3Q19,
                                             "Cumulant", "Smagorinsky", BackendKind::Cuda));
            EXPECT_REJECTED(RepresentationKind::Pdf, LatticeTag::D2Q9, "MRT", "Wale",
                            BackendKind::Cuda, "Execution.Backend");
            EXPECT_REJECTED(RepresentationKind::Pdf, LatticeTag::D3Q27, "BGK", "Smagorinsky",
                            BackendKind::CpuSerial, "Physics.Sgs");
            EXPECT_REJECTED(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "None",
                            static_cast<BackendKind>(99), "Execution.Backend");
            EXPECT_REJECTED(RepresentationKind::Pdf, LatticeTag::D2Q5, "BGK", "None",
                            BackendKind::CpuSerial, "Physics.Lattice");
            EXPECT_REJECTED(RepresentationKind::Moment, LatticeTag::D2Q9, "Cumulant", "None",
                            BackendKind::CpuSerial, "Physics.Lattice");
            EXPECT_REJECTED(RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "UnknownSgs",
                            BackendKind::CpuSerial, "Physics.Sgs");
        }

        template <typename Lattice> void check_pdf_registry_matches_table()
        {
            const auto &registry = dynamics::pdf_collision_registry<Lattice>();
            const auto tag = lattice_tag_of<Lattice>;
            for (const RuleInfo &rule : dynamics::kRuleTable)
            {
                const bool expected = rule_supports(RepresentationKind::Pdf, tag, rule.name);
                EXPECT_EQ(registry.contains(std::string(rule.name)), expected)
                    << "PDF registry key '" << rule.name << "' on " << lattice_name(tag);
            }
        }

        template <typename Lattice> void check_moment_registry_matches_table()
        {
            using Sgs = dynamics::relaxation::NoSgs;
            const auto &registry =
                dynamics::moment_collision_registry<Lattice, double, double, Sgs, false>();
            const auto tag = lattice_tag_of<Lattice>;
            for (const RuleInfo &rule : dynamics::kRuleTable)
            {
                const bool expected = rule_supports(RepresentationKind::Moment, tag, rule.name);
                EXPECT_EQ(registry.contains(std::string(rule.name)), expected)
                    << "Moment registry key '" << rule.name << "' on " << lattice_name(tag);
            }
        }

        TEST(CapabilityTable, RegistriesMatchTheTable)
        {
            check_pdf_registry_matches_table<core::lattice::D2Q9>();
            check_pdf_registry_matches_table<core::lattice::D3Q19>();
            check_pdf_registry_matches_table<core::lattice::D3Q27>();

            check_moment_registry_matches_table<core::lattice::D2Q9>();
            check_moment_registry_matches_table<core::lattice::D3Q19>();
            check_moment_registry_matches_table<core::lattice::D3Q27>();
        }

        TEST(CapabilityTable, CouplingTableRejectsUnsupportedMomentCombinations)
        {
            using dynamics::CouplingKind;
            using dynamics::validate_coupling;

            EXPECT_NO_THROW(validate_coupling(RepresentationKind::Pdf, CouplingKind::Boussinesq,
                                              BackendKind::CpuSerial));
            EXPECT_NO_THROW(validate_coupling(RepresentationKind::Moment, CouplingKind::Boussinesq,
                                              BackendKind::CpuSerial));

            const std::string pseudo = invalid_message(
                [&]
                {
                    validate_coupling(RepresentationKind::Moment, CouplingKind::Pseudopotential,
                                      BackendKind::CpuSerial);
                });
            EXPECT_NE(pseudo.find("Physics.Coupling"), std::string::npos) << pseudo;
            EXPECT_NE(pseudo.find("Moment"), std::string::npos) << pseudo;

            const std::string phase_field = invalid_message(
                [&]
                {
                    validate_coupling(RepresentationKind::Moment, CouplingKind::PhaseField,
                                      BackendKind::CpuSerial);
                });
            EXPECT_NE(phase_field.find("Physics.Coupling"), std::string::npos) << phase_field;
            EXPECT_NE(phase_field.find("Moment"), std::string::npos) << phase_field;

            const std::string device = invalid_message(
                [&]
                {
                    validate_coupling(RepresentationKind::Moment, CouplingKind::Boussinesq,
                                      BackendKind::Cuda);
                });
            EXPECT_NE(device.find("Physics.Coupling"), std::string::npos) << device;
            EXPECT_NE(device.find("Cuda"), std::string::npos) << device;
        }

        TEST(CapabilityTable, PerBlockRepresentationAllowsMomentFluidWithPdfScalar)
        {
            // 表征是每个分布的属性：流体块可选 Moment，温度标量块始终是 PDF。
            BlockDefinition fluid{"fluid", BlockKind::Fluid, LatticeTag::D2Q9, {}, true, true,
                                  "BGK"};
            fluid.representation = RepresentationKind::Moment;
            BlockDefinition temperature{
                "temperature", BlockKind::Scalar, LatticeTag::D2Q5, {"temperature"}, false,
                false,         "ThermalBGK"};
            const ModelDefinition definition{"ThermalConvection", {fluid, temperature}};
            EXPECT_EQ(definition.blocks[0].representation, RepresentationKind::Moment);
            EXPECT_EQ(definition.blocks[1].representation, RepresentationKind::Pdf);
            EXPECT_TRUE(rule_supports(RepresentationKind::Moment, LatticeTag::D2Q9, "BGK"));
            EXPECT_NO_THROW(dynamics::validate_coupling(RepresentationKind::Moment,
                                                        dynamics::CouplingKind::Boussinesq,
                                                        BackendKind::CpuOmp));
        }

        TEST(CapabilityTable, SgsKeysAreOrthogonalToDynamics)
        {
            const auto &d2q9 = dynamics::pdf_collision_registry<core::lattice::D2Q9>();
            EXPECT_TRUE(d2q9.contains(std::string("BGK+Smagorinsky")));
            EXPECT_TRUE(d2q9.contains(std::string("BGK+Wale")));
            EXPECT_TRUE(d2q9.contains(std::string("MRT+Smagorinsky")));
            EXPECT_TRUE(d2q9.contains(std::string("CentralMoment+Wale")));

            const auto &d3q27 = dynamics::pdf_collision_registry<core::lattice::D3Q27>();
            EXPECT_FALSE(d3q27.contains(std::string("BGK+Smagorinsky")));
            EXPECT_FALSE(d3q27.contains(std::string("BGK+Wale")));
        }

#ifdef OPENCAL_ENABLE_CUDA
        // 设备端碰撞核由各模型自注册。能力表说某个规则在某个格子上可用，设备注册表
        // 就必须有对应实现：缺一个入口过去会静默按 BGK 跑，现在会在查找处报错。
        TEST(CapabilityTable, GpuCollisionRegistryCoversEverySupportedRule)
        {
            const LatticeTag lattices[] = {LatticeTag::D2Q9, LatticeTag::D3Q19, LatticeTag::D3Q27};
            for (const dynamics::RuleInfo &rule : dynamics::kRuleTable)
            {
                if (!rule.pdf)
                    continue;
                for (const LatticeTag lattice : lattices)
                {
                    if (!dynamics::lattice_supported(rule, lattice))
                        continue;
                    EXPECT_TRUE(backend::find_gpu_collision(rule.name, lattice).has_value())
                        << "rule " << rule.name << " has no GPU collision kernel on "
                        << lattice_name(lattice);
                }
            }
            // 标量块在 D2Q5/D3Q7 上跑 BGK，设备端同样要有实现。
            EXPECT_TRUE(backend::find_gpu_collision("BGK", LatticeTag::D2Q5).has_value());
            EXPECT_TRUE(backend::find_gpu_collision("BGK", LatticeTag::D3Q7).has_value());
        }
#endif

    } // namespace
} // namespace opencal
