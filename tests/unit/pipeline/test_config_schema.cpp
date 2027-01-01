// ============================================================================
//  test_config_schema.cpp — schema validation, overrides and generated keys
// ============================================================================

#include <OpenCAL/config/lbm_keys.hpp>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
    namespace fs = std::filesystem;

    const char *kMinimalConfig = R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]
Physics:
  Model: "IsothermalFlow"
  Re: 100.0
  L0: 1.0
Execution:
  MaxSteps: 5
  Backend: "CpuSerial"
)YAML";

    class TempYaml
    {
      public:
        explicit TempYaml(const std::string &yaml)
            : path_(fs::temp_directory_path() /
                    ("opencal_cfg_" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                     ".yaml"))
        {
            std::ofstream out(path_, std::ios::binary | std::ios::trunc);
            out << yaml;
        }

        ~TempYaml()
        {
            std::error_code error;
            fs::remove(path_, error);
        }

        TempYaml(const TempYaml &) = delete;
        TempYaml &operator=(const TempYaml &) = delete;

        const fs::path &path() const
        {
            return path_;
        }

      private:
        fs::path path_;
    };

    paramweave::Parameter load_config(
        const std::string &yaml, const std::unordered_map<std::string, std::string> &overrides = {})
    {
        TempYaml file(yaml);
        paramweave::Parameter parameter;
        parameter.load(file.path().string(), overrides);
        return parameter;
    }

    cfg::View parse_unvalidated(const std::string &yaml)
    {
        TempYaml file(yaml);
        cfg::ConfigWeave weave;
        weave.from_file(file.path().string());
        auto result = weave.run();
        if (!result.root)
            throw std::runtime_error("test config produced no root");
        return result.view();
    }

    std::string config_with_physics(const std::string &physics_extra)
    {
        return "Domain:\n"
               "  Resolution: 8\n"
               "  Size: [1.0, 1.0, 0.0]\n"
               "Physics:\n"
               "  Model: \"IsothermalFlow\"\n"
               "  Re: 100.0\n"
               "  L0: 1.0\n" +
               physics_extra +
               "Execution:\n"
               "  MaxSteps: 5\n"
               "  Backend: \"CpuSerial\"\n";
    }

    TEST(ConfigSchema, ArrayOverrideMatchesComponentOverrides)
    {
        const std::string yaml = config_with_physics("  BodyForce: [0.0, 0.0, 0.0]\n");
        const auto whole = load_config(yaml, {{"Physics.BodyForce", "[0.00001, 0.0, 0.0]"}});
        const auto components = load_config(yaml, {{"Physics.BodyForce[0]", "0.00001"},
                                                   {"Physics.BodyForce[1]", "0.0"},
                                                   {"Physics.BodyForce[2]", "0.0"}});
        const auto whole_force = paramweave::get<paramweave::PhysicsBodyforceKey>(whole.view());
        const auto component_force =
            paramweave::get<paramweave::PhysicsBodyforceKey>(components.view());
        ASSERT_EQ(whole_force.size(), 3u);
        EXPECT_EQ(whole_force, component_force);
        EXPECT_DOUBLE_EQ(whole_force[0], 0.00001);
    }

    TEST(ConfigSchema, RejectsInvalidOverrideLiterals)
    {
        const std::string yaml = config_with_physics("  BodyForce: [0.0, 0.0, 0.0]\n");
        EXPECT_THROW(load_config(yaml, {{"Physics.BodyForce", "not_an_array"}}),
                     std::runtime_error);
        EXPECT_THROW(load_config(yaml, {{"Physics.BodyForce", "[0.1, \"x\", 0.0]"}}),
                     std::runtime_error);
        EXPECT_THROW(load_config(yaml, {{"Physics.BodyForce", "[0.1,"}}), std::runtime_error);
    }

    TEST(ConfigSchema, ObjectOverrideIsParsedAsObject)
    {
        const auto parameter = load_config(
            kMinimalConfig, {{"Execution.Convergence", "{Enabled: false, Mode: Absolute}"}});
        EXPECT_FALSE(paramweave::get_or_default<paramweave::ExecutionConvergenceEnabledKey>(
            parameter.view()));
        EXPECT_EQ(
            paramweave::get_or_default<paramweave::ExecutionConvergenceModeKey>(parameter.view()),
            "Absolute");
    }

    TEST(ConfigSchema, RejectsScalarAndVectorTypeMismatches)
    {
        EXPECT_THROW(load_config(config_with_physics("  BodyForce: \"1,2,3\"\n")),
                     std::runtime_error);
        EXPECT_THROW(load_config("Domain:\n  Resolution: [16]\nPhysics:\n  L0: 1.0\n"),
                     std::runtime_error);
        EXPECT_THROW(load_config("Domain:\n  Resolution: 8\n  Size: [1.0, 1.0, 0.0]\n"
                                 "Physics:\n  L0: 1.0\nExecution:\n  MaxSteps: {}\n"),
                     std::runtime_error);
        EXPECT_THROW(load_config("Domain:\n  Resolution: 8\n  Periodic: [1, 2]\n"
                                 "Physics:\n  L0: 1.0\n"),
                     std::runtime_error);
        EXPECT_THROW(load_config("Domain:\n  Resolution: 8\n  Decomposition:\n"
                                 "    Blocks: [1, \"x\"]\nPhysics:\n  L0: 1.0\n"),
                     std::runtime_error);
        EXPECT_THROW(load_config(config_with_physics("  BodyForce: [0.1, \"x\", 0.0]\n")),
                     std::runtime_error);
    }

    TEST(ConfigSchema, RejectsUnknownNestedKeysWithFullPath)
    {
        const std::string base = R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]
Physics:
  Model: "IsothermalFlow"
  Re: 100.0
  L0: 1.0
Execution:
  MaxSteps: 5
  Observers:
    - type: "FieldSnapshot"
      interval: 1
      unknown_key: 1
)YAML";
        try
        {
            load_config(base);
            FAIL() << "unknown observer key must be rejected";
        }
        catch (const std::runtime_error &error)
        {
            const std::string message = error.what();
            EXPECT_NE(message.find("Execution.Observers[0].unknown_key"), std::string::npos)
                << message;
        }

        const std::string zone_unknown = R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]
Physics:
  L0: 1.0
Zones:
  - name: "box"
    boundary: "BounceBack"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 0.0] }
    unknown_key: 1
)YAML";
        try
        {
            load_config(zone_unknown);
            FAIL() << "unknown zone key must be rejected";
        }
        catch (const std::runtime_error &error)
        {
            const std::string message = error.what();
            EXPECT_NE(message.find("Zones[0].unknown_key"), std::string::npos) << message;
        }

        const std::string material_unknown = R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]
Physics:
  L0: 1.0
Materials:
  water:
    density: 1000
    unknown_key: 1
)YAML";
        try
        {
            load_config(material_unknown);
            FAIL() << "unknown material key must be rejected";
        }
        catch (const std::runtime_error &error)
        {
            const std::string message = error.what();
            EXPECT_NE(message.find("Materials.water.unknown_key"), std::string::npos) << message;
        }
    }

    TEST(ConfigSchema, RejectsObserverFieldTypeMismatch)
    {
        const std::string yaml = R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]
Physics:
  L0: 1.0
Execution:
  MaxSteps: 5
  Observers:
    - type: "PointProbe"
      interval: "abc"
)YAML";
        EXPECT_THROW(load_config(yaml), std::runtime_error);
    }

    TEST(ConfigSchema, OptionalKeysUseSchemaDefaultsAndRequiredKeysFail)
    {
        const auto parameter = load_config(kMinimalConfig);
        EXPECT_DOUBLE_EQ(
            paramweave::get_or_default<paramweave::PhysicsLatticevelocityKey>(parameter.view()),
            0.05);
        EXPECT_EQ(paramweave::get_or_default<paramweave::ExecutionBackendKey>(parameter.view()),
                  "CpuSerial");
        EXPECT_EQ(paramweave::get_or_default<paramweave::PhysicsDynamicsKey>(parameter.view()),
                  "BGK");
        EXPECT_EQ(paramweave::get_or_default<paramweave::ExecutionMaxstepsKey>(parameter.view()),
                  5);

        const std::string missing_required = "Domain:\n  Size: [1.0, 1.0, 0.0]\n"
                                             "Physics:\n  L0: 1.0\n";
        try
        {
            load_config(missing_required);
            FAIL() << "missing required key must be rejected";
        }
        catch (const std::runtime_error &error)
        {
            const std::string message = error.what();
            EXPECT_NE(message.find("Domain.Resolution"), std::string::npos) << message;
        }
    }

    TEST(ConfigSchema, RejectsUnknownAndInvalidOverridePaths)
    {
        EXPECT_THROW(load_config(kMinimalConfig, {{"Physics.DoesNotExist", "1"}}),
                     std::runtime_error);
        EXPECT_THROW(load_config(kMinimalConfig, {{"Execution.Observers.0.interval", "1"}}),
                     std::runtime_error);
        EXPECT_THROW(load_config(kMinimalConfig, {{"Execution.Observers[3].interval", "1"}}),
                     std::runtime_error);
    }

    TEST(ConfigSchema, FullNestedConfigIsAccepted)
    {
        const std::string yaml = R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]
  Periodic: ["x", "y"]
Physics:
  Model: "IsothermalFlow"
  Representation: "Pdf"
  Lattice: "D2Q9"
  Dynamics: "BGK"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05
InitialCondition:
  type: "UniformFlow"
  velocity: [0.02, 0.0, 0.0]
  rho: 1.0
Execution:
  MaxSteps: 5
  Backend: "CpuSerial"
  Convergence:
    Enabled: false
  Observers:
    - type: "FieldSnapshot"
      interval: 5
    - type: "PointProbe"
      x: 1
      y: 1
      z: 0
    - type: "LineProbe"
      axis: 0
      y: 1
    - type: "ForceCoefficients"
      zones: ["body"]
      ref_velocity: 0.05
      flow_dir_x: 1.0
    - type: "StrouhalNumber"
      zones: ["body"]
      ref_length: 1.0
      ref_vel: 0.05
Materials:
  water:
    density: 1000
    phase_value: -1.0
    viscosity_model:
      type: "Carreau"
      mu0: 0.02
      mu_inf: 0.002
      lambda: 1.0
      exponent: 0.5
Zones:
  - name: "body"
    boundary: "BounceBack"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.5, 0.5, 0.0] }
    material: "water"
)YAML";
        EXPECT_NO_THROW(load_config(yaml));
    }

    TEST(ConfigSchema, GeneratedKeyReadsDistinguishMissingAndTypeErrors)
    {
        const auto parameter = load_config(kMinimalConfig);
        auto missing = paramweave::try_get<paramweave::PhysicsBodyforceKey>(parameter.view());
        ASSERT_FALSE(missing.has_value());
        EXPECT_EQ(missing.error().code, cfg::Errc::MissingKey);
        EXPECT_DOUBLE_EQ(
            paramweave::get_or_default<paramweave::PhysicsBodyforceKey>(parameter.view())[0], 0.0);
        auto present = paramweave::get_if_present<paramweave::PhysicsReKey>(parameter.view());
        ASSERT_TRUE(present.has_value());
        EXPECT_DOUBLE_EQ(*present, 100.0);
        EXPECT_FALSE(
            paramweave::get_if_present<paramweave::PhysicsPrKey>(parameter.view()).has_value());

        const cfg::View bad_physics =
            parse_unvalidated("Physics:\n  BodyForce: \"bad\"\n  LatticeVelocity: \"bad\"\n");
        auto wrong_type = paramweave::try_get<paramweave::PhysicsBodyforceKey>(bad_physics);
        ASSERT_FALSE(wrong_type.has_value());
        EXPECT_EQ(wrong_type.error().code, cfg::Errc::TypeMismatch);
        EXPECT_THROW(paramweave::get_or_default<paramweave::PhysicsLatticevelocityKey>(bad_physics),
                     std::runtime_error);
    }

    TEST(ConfigSchema, GeneratedKeysCarrySchemaDefaults)
    {
        EXPECT_TRUE(paramweave::PhysicsLatticevelocityKey::has_default);
        EXPECT_DOUBLE_EQ(paramweave::PhysicsLatticevelocityKey::default_value(), 0.05);
        EXPECT_TRUE(paramweave::ExecutionObserversAnyIntervalKey::has_default);
        EXPECT_EQ(paramweave::ExecutionObserversAnyIntervalKey::default_value(), 100);
        EXPECT_EQ(paramweave::ExecutionObserversAnyLineprobeAxisKey::default_value(), 1);
        EXPECT_EQ(paramweave::ExecutionObserversAnyFlowrateAxisKey::default_value(), 2);
    }
} // namespace
