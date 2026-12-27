#include <OpenCAL/core/config.hpp>

#include <OpenCAL/core/assert_policy.hpp>

#include <limits>
#include <string>

namespace opencal
{
    void validate_grid_spec(const GridSpec &grid)
    {
        ASSERT_ENSURE(grid.Nx > 0 && grid.Ny > 0 && grid.Nz > 0, ConfigValidationFailed, "Domain",
                      "resolved grid dimensions must be positive (got " + std::to_string(grid.Nx) +
                          " x " + std::to_string(grid.Ny) + " x " + std::to_string(grid.Nz) + ")");
        ASSERT_ENSURE(grid.Nx <= kMaxGridExtent && grid.Ny <= kMaxGridExtent &&
                          grid.Nz <= kMaxGridExtent,
                      ConfigValidationFailed, "Domain",
                      "resolved grid extent exceeds the supported per-axis maximum " +
                          std::to_string(kMaxGridExtent));

        constexpr core::Index kMaxIndex = std::numeric_limits<core::Index>::max();
        ASSERT_ENSURE(grid.Nx <= kMaxIndex / grid.Ny, ConfigValidationFailed, "Domain",
                      "resolved grid node count overflows the storage index (Nx * Ny)");
        (void)grid.num_nodes();
    }

} // namespace opencal
