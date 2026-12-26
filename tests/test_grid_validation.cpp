// ============================================================================
//  test_grid_validation.cpp — resolved grid dimensions and node-count bounds
// ============================================================================

#include <OpenCAL/core/config.hpp>

#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace opencal
{
    namespace
    {

        namespace fs = std::filesystem;

        constexpr core::Index kValidNx = 16;
        constexpr core::Index kValidNy = 8;
        constexpr core::Index kValidNz = 4;
        constexpr core::Index kOverflowNz = 5;

        class GridConfigFile
        {
          public:
            GridConfigFile(std::string name, const std::string &yaml)
                : path_(fs::temp_directory_path() / ("opencal_grid_" + name + ".yaml"))
            {
                std::ofstream out(path_);
                out << yaml;
            }

            ~GridConfigFile()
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

        TEST(GridValidation, ValidGridSpecPasses)
        {
            GridSpec grid;
            grid.Nx = kValidNx;
            grid.Ny = kValidNy;
            grid.Nz = kValidNz;
            EXPECT_NO_THROW(validate_grid_spec(grid));
        }

        TEST(GridValidation, RejectsMissingOrZeroDimensions)
        {
            GridSpec grid;
            EXPECT_THROW(validate_grid_spec(grid), std::exception);
            grid.Nx = kValidNx;
            grid.Ny = kValidNy;
            grid.Nz = 0;
            EXPECT_THROW(validate_grid_spec(grid), std::exception);
        }

        TEST(GridValidation, RejectsAxisBeyondSignedCoordinateRange)
        {
            GridSpec grid;
            grid.Nx = kMaxGridExtent + 1;
            grid.Ny = 1;
            grid.Nz = 1;
            EXPECT_THROW(validate_grid_spec(grid), std::exception);
        }

        TEST(GridValidation, RejectsNodeProductOverflow)
        {
            GridSpec grid;
            grid.Nx = kMaxGridExtent;
            grid.Ny = kMaxGridExtent;
            grid.Nz = kOverflowNz;
            EXPECT_THROW(validate_grid_spec(grid), std::exception);
        }

        TEST(GridValidation, ConfigSetupAcceptsDomainSize)
        {
            GridConfigFile file("valid", R"(
Domain:
  Resolution: 4
  Size: [1.0, 1.0, 0.0]
Physics:
  L0: 1.0
)");

            const Config config = Config::setup(file.view(), "grid_valid");
            EXPECT_EQ(config.grid.Nx, 4u);
            EXPECT_EQ(config.grid.Ny, 4u);
            EXPECT_EQ(config.grid.Nz, 1u);
        }

        TEST(GridValidation, ConfigSetupRejectsUnresolvedGrid)
        {
            GridConfigFile file("empty", R"(
Physics:
  L0: 1.0
)");
            EXPECT_THROW(Config::setup(file.view(), "grid_empty"), std::exception);
        }

        TEST(GridValidation, ConfigSetupRejectsExtentOverflow)
        {
            GridConfigFile file("extent_overflow", R"(
Domain:
  Resolution: 2
  Size: [1.0e18, 1.0, 0.0]
Physics:
  L0: 1.0
)");
            EXPECT_THROW(Config::setup(file.view(), "grid_extent_overflow"), std::exception);
        }

        TEST(GridValidation, ConfigSetupRejectsNodeProductOverflow)
        {
            GridConfigFile file("node_overflow", R"(
Domain:
  Resolution: 2
  Size: [1.0e9, 1.0e9, 1.0e9]
Physics:
  L0: 1.0
)");
            EXPECT_THROW(Config::setup(file.view(), "grid_node_overflow"), std::exception);
        }

        TEST(GridValidation, ConfigSetupRejectsZoneExtentOverflow)
        {
            GridConfigFile file("zone_overflow", R"(
Domain:
  Resolution: 2
Physics:
  L0: 1.0
Zones:
- geometry:
    type: Box
    min: [0.0, 0.0, 0.0]
    max: [1.0e18, 1.0, 1.0]
)");
            EXPECT_THROW(Config::setup(file.view(), "grid_zone_overflow"), std::exception);
        }

        TEST(GridValidation, ZoneExtentUsesRoundedCountPlusOne)
        {
            GridConfigFile file("zone_extent_rounding", R"(
Domain:
  Resolution: 2
Physics:
  L0: 1.0
Zones:
- geometry:
    type: Box
    min: [1.1, -2.0, 10.0]
    max: [3.3, -0.5, 10.2]
)");
            const Config config = Config::setup(file.view(), "grid_zone_rounding");
            EXPECT_EQ(config.grid.Nx, 5);
            EXPECT_EQ(config.grid.Ny, 4);
            EXPECT_EQ(config.grid.Nz, 1);
        }

    } // namespace
} // namespace opencal
