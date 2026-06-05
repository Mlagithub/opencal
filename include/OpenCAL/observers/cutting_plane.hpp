#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <vector>
#include <string>
#include <fstream>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Cutting plane observer — exports a 2D slice of a 3D field.
 *
 * Samples macroscopic fields (ρ, u, or a scalar) on a specified
 * cutting plane and writes them as CSV. Useful for:
 *   - Visualizing 3D multiphase interfaces (dam break, bubble rise)
 *   - Extracting 2D profiles from 3D simulations
 *   - Comparing slices at different z-positions
 *
 * The plane is defined by a fixed coordinate on one axis:
 *   - axis=0: constant-x plane (yz-slice) at x=position
 *   - axis=1: constant-y plane (xz-slice) at y=position
 *   - axis=2: constant-z plane (xy-slice) at z=position
 *
 * Output CSV columns: Step, ix, iy, iz, rho, ux, uy, uz
 * (written as time-series with spatial coordinates).
 */
class CuttingPlane : public CsvTimeSeriesObserver {
public:
    /**
     * @param macro         Macroscopic field (read-only).
     * @param Nx,Ny,Nz      Grid dimensions.
     * @param interval      Sampling interval.
     * @param filepath      Output CSV path.
     * @param plane_axis    Axis normal to the plane: 0=x, 1=y, 2=z.
     * @param plane_pos     Grid index of the plane along plane_axis.
     */
    CuttingPlane(const domain::MacroField& macro,
                 core::Index Nx, core::Index Ny, core::Index Nz,
                 core::Index interval,
                 const std::string& filepath,
                 int plane_axis, core::Index plane_pos)
        : CsvTimeSeriesObserver(filepath, interval,
                                build_columns()),
          macro_(macro),
          Nx_(Nx), Ny_(Ny), Nz_(Nz),
          plane_axis_(plane_axis), plane_pos_(plane_pos)
    {
        build_indices();
    }

    explicit CuttingPlane(const core::CuttingPlaneConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval,
                                build_columns()),
          macro_(*cfg.macro),
          Nx_(cfg.Nx), Ny_(cfg.Ny), Nz_(cfg.Nz),
          plane_axis_(cfg.plane_axis), plane_pos_(cfg.plane_pos)
    {
        build_indices();
    }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("CuttingPlane", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::CuttingPlaneConfig&>(base);
                return std::make_unique<CuttingPlane>(cfg);
            });
    }();

    /**
     * @brief Write the full cutting plane as a single snapshot CSV.
     *
     * Unlike the time-series output, this writes ALL plane nodes
     * at one timestep with format: x, y, z, rho, ux, uy, uz
     */
    void write_snapshot(const std::string& filepath,
                        core::Index /*step*/, int /*parity*/) const
    {
        std::ofstream out(filepath);
        if (!out.is_open()) return;

        out << "x,y,z,rho,ux,uy,uz\n";
        for (core::Index idx : plane_indices_) {
            core::Index ix, iy, iz;
            if (Nz_ > 1) {
                domain::index_to_coord(idx, Nx_, Ny_, ix, iy, iz);
            } else {
                domain::index_to_coord(idx, Nx_, ix, iy);
                iz = 0;
            }
            out << ix << "," << iy << "," << iz << ","
                << macro_.rho(idx) << ","
                << macro_.ux(idx) << "," << macro_.uy(idx) << ","
                << macro_.uz(idx) << "\n";
        }
    }

    /// Number of nodes in the cutting plane.
    core::Index num_plane_nodes() const { return plane_indices_.size(); }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override
    {
        // Compute average and max values on the plane
        core::real_t avg_rho = 0, max_u = 0;
        for (core::Index idx : plane_indices_) {
            avg_rho += macro_.rho(idx);
            core::real_t u2 = macro_.ux(idx)*macro_.ux(idx)
                            + macro_.uy(idx)*macro_.uy(idx)
                            + macro_.uz(idx)*macro_.uz(idx);
            if (u2 > max_u) max_u = u2;
        }
        avg_rho /= static_cast<core::real_t>(plane_indices_.size());
        return {avg_rho, std::sqrt(max_u)};
    }

private:
    static std::vector<std::string> build_columns() {
        return {"AvgRho", "MaxU"};
    }

    void build_indices() {
        if (plane_axis_ == 0) {
            // Constant-x plane
            core::Index ix = std::min(plane_pos_, Nx_ - 1);
            for (core::Index iz = 0; iz < Nz_; ++iz)
                for (core::Index iy = 0; iy < Ny_; ++iy)
                    plane_indices_.push_back(iz * Nx_ * Ny_ + iy * Nx_ + ix);
        } else if (plane_axis_ == 1) {
            // Constant-y plane
            core::Index iy = std::min(plane_pos_, Ny_ - 1);
            for (core::Index iz = 0; iz < Nz_; ++iz)
                for (core::Index ix = 0; ix < Nx_; ++ix)
                    plane_indices_.push_back(iz * Nx_ * Ny_ + iy * Nx_ + ix);
        } else {
            // Constant-z plane
            core::Index iz = std::min(plane_pos_, Nz_ - 1);
            for (core::Index iy = 0; iy < Ny_; ++iy)
                for (core::Index ix = 0; ix < Nx_; ++ix)
                    plane_indices_.push_back(iz * Nx_ * Ny_ + iy * Nx_ + ix);
        }
    }

    const domain::MacroField& macro_;
    core::Index Nx_, Ny_, Nz_;
    int plane_axis_;
    core::Index plane_pos_;
    std::vector<core::Index> plane_indices_;
};

} // namespace opencal::observers
