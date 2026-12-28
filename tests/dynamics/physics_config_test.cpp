// ============================================================================
//  physics_config_test.cpp — shared Physics.* normalisation and SGS defaults
// ============================================================================
//
//  Both representations read the same YAML keys.  These tests pin the alias
//  folding, the single source of the SGS defaults (runtime classes, the parser
//  and the schema text), and the WALE coefficient update keeping the filter
//  width it was constructed with.

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/dynamics/sgs/sgs_constants.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../test_tolerances.hpp"

namespace opencal
{
    namespace
    {

        namespace fs = std::filesystem;

        class ParamsFile
        {
          public:
            ParamsFile(std::string name, const std::string &yaml)
                : path_(fs::temp_directory_path() / ("opencal_physics_" + name + ".yaml"))
            {
                std::ofstream out(path_);
                out << yaml;
            }

            ~ParamsFile()
            {
                std::error_code ec;
                fs::remove(path_, ec);
            }

            cfg::View view()
            {
                cfg::ConfigWeave weave;
                weave.from_file(path_.string());
                auto result = weave.run();
                if (!result.root)
                    throw std::runtime_error("test config produced no root");
                params_ = std::make_unique<paramweave::Parameter>(result.root);
                return params_->view();
            }

          private:
            fs::path path_;
            std::unique_ptr<paramweave::Parameter> params_;
        };

        std::string trim(std::string text)
        {
            const auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
            text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
            text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
            return text;
        }

        std::optional<double> schema_default(const std::string &key)
        {
            const fs::path schema = fs::path(OPENCAL_SOURCE_DIR) / "schema" / "lbm_parameters.yaml";
            std::ifstream in(schema);
            if (!in)
                return std::nullopt;
            bool in_section = false;
            std::string line;
            while (std::getline(in, line))
            {
                const std::string trimmed = trim(line);
                if (trimmed == key + ":")
                {
                    in_section = true;
                    continue;
                }
                if (!in_section)
                    continue;
                if (trimmed.rfind("default:", 0) == 0)
                {
                    const std::string value = trim(trimmed.substr(8));
                    try
                    {
                        return std::stod(value);
                    }
                    catch (const std::exception &)
                    {
                        return std::nullopt;
                    }
                }
                if (!trimmed.empty() && !std::isspace(static_cast<unsigned char>(line.front())) &&
                    trimmed != key + ":")
                {
                    break;
                }
            }
            return std::nullopt;
        }

        TEST(PhysicsConfig, AliasFoldsIntoBaseRulePlusWrapper)
        {
            using dynamics::normalize_physics;

            const auto smagorinsky = normalize_physics("Smagorinsky", "None");
            EXPECT_EQ(smagorinsky.dynamics, "BGK");
            EXPECT_EQ(smagorinsky.sgs, SgsVariant::Smagorinsky);
            EXPECT_NEAR(smagorinsky.smagorinsky_cs,
                        static_cast<double>(dynamics::kDefaultSmagorinskyCs), kTestToleranceExact);
            EXPECT_NEAR(smagorinsky.wale_cw, static_cast<double>(dynamics::kDefaultWaleCw),
                        kTestToleranceExact);

            const auto wale = normalize_physics("Wale", "");
            EXPECT_EQ(wale.dynamics, "BGK");
            EXPECT_EQ(wale.sgs, SgsVariant::Wale);

            // An explicit Sgs wins and keeps the base rule as spelled, so the
            // conflicting pair reaches validation instead of being rewritten.
            const auto explicit_sgs = normalize_physics("Smagorinsky", "Wale");
            EXPECT_EQ(explicit_sgs.dynamics, "Smagorinsky");
            EXPECT_EQ(explicit_sgs.sgs, SgsVariant::Wale);

            const auto orthogonal = normalize_physics("CentralMoment", "Smagorinsky",
                                                      core::real_t(0.17), core::real_t(0.37));
            EXPECT_EQ(orthogonal.dynamics, "CentralMoment");
            EXPECT_EQ(orthogonal.sgs, SgsVariant::Smagorinsky);
            EXPECT_NEAR(orthogonal.smagorinsky_cs, 0.17, kTestToleranceExact);
            EXPECT_NEAR(orthogonal.wale_cw, 0.37, kTestToleranceExact);
        }

        TEST(PhysicsConfig, UnknownSgsNamesTheField)
        {
            try
            {
                dynamics::normalize_physics("BGK", "Bogus");
                FAIL() << "unknown Sgs value was accepted";
            }
            catch (const std::invalid_argument &error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("Physics.Sgs"), std::string::npos);
                EXPECT_NE(message.find("Smagorinsky"), std::string::npos);
                EXPECT_NE(message.find("Wale"), std::string::npos);
            }
        }

        TEST(PhysicsConfig, ConflictingAliasAndWrapperIsRejected)
        {
            try
            {
                dynamics::validate_physics(RepresentationKind::Pdf, LatticeTag::D2Q9, "Smagorinsky",
                                           "Wale", BackendKind::CpuSerial);
                FAIL() << "conflicting alias and explicit wrapper was accepted";
            }
            catch (const std::invalid_argument &error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("SGS alias"), std::string::npos) << message;
                EXPECT_NE(message.find("Physics.Dynamics"), std::string::npos) << message;
                EXPECT_NE(message.find("Physics.Sgs"), std::string::npos) << message;
                // The message must name the wrapper the user wrote and offer both
                // ways out: keep the wrapper with a base rule, or drop it for the alias.
                EXPECT_NE(message.find("Sgs='Wale'"), std::string::npos) << message;
                EXPECT_NE(message.find("base rule"), std::string::npos) << message;
                EXPECT_NE(message.find("Sgs to None"), std::string::npos) << message;
                EXPECT_EQ(message.find("Sgs='Smagorinsky'"), std::string::npos) << message;
            }

            try
            {
                dynamics::validate_physics(RepresentationKind::Pdf, LatticeTag::D2Q9, "Wale",
                                           "Smagorinsky", BackendKind::CpuSerial);
                FAIL() << "conflicting alias and explicit wrapper was accepted";
            }
            catch (const std::invalid_argument &error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("Sgs='Smagorinsky'"), std::string::npos) << message;
                EXPECT_NE(message.find("base rule"), std::string::npos) << message;
                EXPECT_NE(message.find("Sgs to None"), std::string::npos) << message;
                EXPECT_EQ(message.find("Sgs='Wale'"), std::string::npos) << message;
            }
        }

        TEST(PhysicsConfig, DefaultsAgreeAcrossClassesParserAndSchema)
        {
            const dynamics::NormalizedPhysics defaults;
            EXPECT_EQ(defaults.dynamics, "BGK");
            EXPECT_EQ(defaults.sgs, SgsVariant::None);
            EXPECT_NEAR(defaults.smagorinsky_cs,
                        static_cast<double>(dynamics::kDefaultSmagorinskyCs), kTestToleranceExact);
            EXPECT_NEAR(defaults.wale_cw, static_cast<double>(dynamics::kDefaultWaleCw),
                        kTestToleranceExact);

            EXPECT_NEAR(dynamics::SmagorinskySgs().Cs(),
                        static_cast<double>(dynamics::kDefaultSmagorinskyCs), kTestToleranceExact);
            EXPECT_NEAR(dynamics::WaleSgs().Cw(), static_cast<double>(dynamics::kDefaultWaleCw),
                        kTestToleranceExact);

            const auto schema_cs = schema_default("SmagorinskyCs");
            const auto schema_cw = schema_default("WaleCw");
            ASSERT_TRUE(schema_cs.has_value());
            ASSERT_TRUE(schema_cw.has_value());
            EXPECT_NEAR(*schema_cs, static_cast<double>(dynamics::kDefaultSmagorinskyCs),
                        kTestToleranceExact);
            EXPECT_NEAR(*schema_cw, static_cast<double>(dynamics::kDefaultWaleCw),
                        kTestToleranceExact);
        }

        TEST(PhysicsConfig, ParserFallsBackToTheSharedDefaults)
        {
            ParamsFile file("defaults", R"(
Physics:
  Re: 100.0
)");
            const cfg::View root = file.view();
            const dynamics::NormalizedPhysics parsed = dynamics::parse_physics_config(root);
            EXPECT_EQ(parsed.dynamics, "BGK");
            EXPECT_EQ(parsed.sgs, SgsVariant::None);
            EXPECT_NEAR(parsed.smagorinsky_cs, static_cast<double>(dynamics::kDefaultSmagorinskyCs),
                        kTestToleranceExact);
            EXPECT_NEAR(parsed.wale_cw, static_cast<double>(dynamics::kDefaultWaleCw),
                        kTestToleranceExact);

            auto physics = root.subobj("Physics");
            ASSERT_TRUE(physics.has_value());
            const dynamics::NormalizedPhysics from_subtree =
                dynamics::parse_physics_config(*physics);
            EXPECT_EQ(from_subtree.dynamics, parsed.dynamics);
            EXPECT_EQ(from_subtree.sgs, parsed.sgs);
            EXPECT_NEAR(from_subtree.smagorinsky_cs, parsed.smagorinsky_cs, kTestToleranceExact);
            EXPECT_NEAR(from_subtree.wale_cw, parsed.wale_cw, kTestToleranceExact);
        }

        TEST(PhysicsConfig, PdfAndMomentReadTheSameConstants)
        {
            using Lattice = core::lattice::D2Q9;
            using Base = dynamics::BgkSource<Lattice>;
            using SmagorinskyOp = dynamics::AddSGS<Base, dynamics::SmagorinskySgs, Lattice>;
            using WaleOp = dynamics::AddSGS<Base, dynamics::WaleSgs, Lattice>;

            ParamsFile smag_file("pdf_moment_smag", R"(
Physics:
  Dynamics: "BGK"
  Sgs: "Smagorinsky"
  Re: 100.0
)");
            const cfg::View smag_root = smag_file.view();
            const dynamics::NormalizedPhysics smag_parsed =
                dynamics::parse_physics_config(smag_root);
            dynamics::ComposedCollision<Lattice, SmagorinskyOp> smag(1.0);
            smag.configure(*smag_root.subobj("Physics"));
            EXPECT_NEAR(smag.collision().sgs_model.Cs(), smag_parsed.smagorinsky_cs,
                        kTestToleranceExact);
            EXPECT_NEAR(smag.collision().sgs_model.Cs(),
                        static_cast<double>(dynamics::kDefaultSmagorinskyCs), kTestToleranceExact);

            ParamsFile wale_file("pdf_moment_wale", R"(
Physics:
  Dynamics: "BGK"
  Sgs: "Wale"
  Re: 100.0
)");
            const cfg::View wale_root = wale_file.view();
            const dynamics::NormalizedPhysics wale_parsed =
                dynamics::parse_physics_config(wale_root);
            dynamics::ComposedCollision<Lattice, WaleOp> wale(1.0);
            wale.configure(*wale_root.subobj("Physics"));
            EXPECT_NEAR(wale.collision().sgs_model.Cw(), wale_parsed.wale_cw, kTestToleranceExact);
            EXPECT_NEAR(wale.collision().sgs_model.Cw(),
                        static_cast<double>(dynamics::kDefaultWaleCw), kTestToleranceExact);
        }

        TEST(PhysicsConfig, ParserReadsExplicitConstantsAndAlias)
        {
            ParamsFile file("explicit", R"(
Physics:
  Dynamics: "Wale"
  WaleCw: 0.35
)");
            const dynamics::NormalizedPhysics parsed = dynamics::parse_physics_config(file.view());
            EXPECT_EQ(parsed.dynamics, "BGK");
            EXPECT_EQ(parsed.sgs, SgsVariant::Wale);
            EXPECT_NEAR(parsed.wale_cw, 0.35, kTestToleranceExact);
        }

        TEST(PhysicsConfig, ConstantReaderFallsBackWhenKeyIsNotNumeric)
        {
            ParamsFile file("non_numeric", R"(
Physics:
  SmagorinskyCs: "not-a-number"
  WaleCw: [0.1, 0.2]
)");
            const cfg::View root = file.view();
            auto physics = root.subobj("Physics");
            ASSERT_TRUE(physics.has_value());
            EXPECT_NEAR(
                dynamics::physics_constant_or(*physics, "SmagorinskyCs", core::real_t(0.42)), 0.42,
                kTestToleranceExact);
            EXPECT_NEAR(dynamics::physics_constant_or(*physics, "WaleCw", core::real_t(0.37)), 0.37,
                        kTestToleranceExact);

            const dynamics::NormalizedPhysics parsed = dynamics::parse_physics_config(root);
            EXPECT_NEAR(parsed.smagorinsky_cs, static_cast<double>(dynamics::kDefaultSmagorinskyCs),
                        kTestToleranceExact);
            EXPECT_NEAR(parsed.wale_cw, static_cast<double>(dynamics::kDefaultWaleCw),
                        kTestToleranceExact);
        }

        TEST(PhysicsConfig, ValidateOverloadsAgree)
        {
            struct Case
            {
                RepresentationKind rep;
                LatticeTag lat;
                const char *dyn;
                const char *sgs;
                BackendKind backend;
                bool force;
            };
            const Case cases[] = {
                {RepresentationKind::Pdf, LatticeTag::D2Q9, "BGK", "Smagorinsky",
                 BackendKind::CpuSerial, false},
                {RepresentationKind::Moment, LatticeTag::D3Q19, "CentralMoment", "Wale",
                 BackendKind::Cuda, false},
                {RepresentationKind::Pdf, LatticeTag::D3Q27, "BGK", "Smagorinsky",
                 BackendKind::CpuSerial, false},
                {RepresentationKind::Moment, LatticeTag::D3Q19, "Cumulant", "None",
                 BackendKind::Cuda, false},
                {RepresentationKind::Pdf, LatticeTag::D2Q9, "Smagorinsky", "Wale",
                 BackendKind::CpuSerial, false},
                {RepresentationKind::Moment, LatticeTag::D3Q19, "MRT", "None",
                 BackendKind::CpuSerial, true},
            };

            auto outcome = [](auto &&call)
            {
                try
                {
                    call();
                    return std::string();
                }
                catch (const std::invalid_argument &error)
                {
                    return std::string(error.what());
                }
            };

            bool saw_accept = false;
            bool saw_reject = false;
            for (const Case &c : cases)
            {
                const dynamics::NormalizedPhysics normalized =
                    dynamics::normalize_physics(c.dyn, c.sgs);
                const std::string from_string = outcome(
                    [&]
                    {
                        dynamics::validate_physics(c.rep, c.lat, c.dyn, c.sgs, c.backend, c.force);
                    });
                const std::string from_struct = outcome(
                    [&]
                    { dynamics::validate_physics(c.rep, c.lat, normalized, c.backend, c.force); });
                EXPECT_EQ(from_string, from_struct) << "Dynamics=" << c.dyn << " Sgs=" << c.sgs;
                saw_accept = saw_accept || from_string.empty();
                saw_reject = saw_reject || !from_string.empty();
            }
            EXPECT_TRUE(saw_accept);
            EXPECT_TRUE(saw_reject);
        }

        TEST(PhysicsConfig, MomentSideReadsExplicitConstantsFromYaml)
        {
            ParamsFile file("moment_explicit", R"(
Physics:
  Model: "IsothermalFlow"
  Representation: "Moment"
  Lattice: "D3Q19"
  Dynamics: "BGK"
  Sgs: "Smagorinsky"
  SmagorinskyCs: 0.17
  WaleCw: 0.42
  Re: 100.0
  L0: 1.0
)");
            const dynamics::NormalizedPhysics parsed = dynamics::parse_physics_config(file.view());
            EXPECT_EQ(parsed.dynamics, "BGK");
            EXPECT_EQ(parsed.sgs, SgsVariant::Smagorinsky);
            EXPECT_NEAR(parsed.smagorinsky_cs, 0.17, kTestToleranceExact);
            EXPECT_NEAR(parsed.wale_cw, 0.42, kTestToleranceExact);
        }

        TEST(PhysicsConfig, ConfigureOnlyOverridesPresentConstant)
        {
            using Lattice = core::lattice::D2Q9;
            using Base = dynamics::BgkSource<Lattice>;
            using SmagorinskyOp = dynamics::AddSGS<Base, dynamics::SmagorinskySgs, Lattice>;

            ParamsFile absent("configure_absent", R"(
Physics:
  Re: 100.0
)");
            const cfg::View absent_root = absent.view();
            auto absent_physics = absent_root.subobj("Physics");
            ASSERT_TRUE(absent_physics.has_value());
            dynamics::ComposedCollision<Lattice, SmagorinskyOp> collision(1.0);
            collision.collision().sgs_model.set_Cs(core::real_t(0.23));
            collision.configure(*absent_physics);
            EXPECT_NEAR(collision.collision().sgs_model.Cs(), 0.23, kTestToleranceExact);

            ParamsFile present("configure_present", R"(
Physics:
  SmagorinskyCs: 0.17
)");
            const cfg::View present_root = present.view();
            auto present_physics = present_root.subobj("Physics");
            ASSERT_TRUE(present_physics.has_value());
            collision.configure(*present_physics);
            EXPECT_NEAR(collision.collision().sgs_model.Cs(), 0.17, kTestToleranceExact);
        }

        TEST(PhysicsConfig, WaleSetCwKeepsFilterWidth)
        {
            core::Tensor2<2, core::real_t> S{};
            S(0, 0) = core::real_t(0.1);
            S(0, 1) = core::real_t(0.05);
            S(1, 0) = core::real_t(0.05);
            S(1, 1) = core::real_t(-0.1);

            dynamics::WaleSgs updated(core::real_t(0.5), core::real_t(2.0));
            updated.set_Cw(core::real_t(0.3));

            const dynamics::WaleSgs reference(core::real_t(0.3), core::real_t(2.0));
            const dynamics::WaleSgs unit_filter(core::real_t(0.3), core::real_t(1.0));

            const core::real_t nu_t = reference.compute_nu_t(S);
            EXPECT_GT(nu_t, core::real_t(0));
            EXPECT_NEAR(updated.compute_nu_t(S), nu_t, kTestToleranceExact);
            // The filter width scales (Cw * filter)^2, so dropping it on set_Cw
            // would divide the eddy viscosity by four here.
            EXPECT_NEAR(updated.compute_nu_t(S), core::real_t(4) * unit_filter.compute_nu_t(S),
                        kTestToleranceExact);
        }

    } // namespace
} // namespace opencal
