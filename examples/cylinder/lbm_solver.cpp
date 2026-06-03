#include <OpenCAL/lbm/backend/cpu_serial.hpp>
#include <OpenCAL/lbm/boundaries/bounce_back.hpp>
#include <OpenCAL/lbm/boundaries/equilibrium_bc.hpp>
#include <OpenCAL/lbm/core/lattice/D3Q19.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/domain/flag_field.hpp>
#include <OpenCAL/lbm/domain/index_lists.hpp>
#include <OpenCAL/lbm/dynamics/collision/bgk.hpp>
#include <OpenCAL/lbm/io/config.hpp>
#include <OpenCAL/lbm/io/exporter.hpp>
#include <OpenCAL/lbm/io/logger.hpp>
#include <OpenCAL/lbm/pipeline/scheduler.hpp>
#include <OpenCAL/lbm/pipeline/sweeps.hpp>
#include <OpenCAL/lbm/preprocessing/box_builder.hpp>
#include <OpenCAL/lbm/preprocessing/indicators.hpp>
#include <OpenCAL/lbm/preprocessing/stl_parser.hpp>
#include <OpenCAL/lbm/preprocessing/voxelizer.hpp>
#include <memory>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

int main(int argc, char **argv) {
  using namespace opencal::lbm;
  io::init_lbm_logger("cylinder.log");
  kp::io::message("Starting 3D Cylinder Flow Solver...");

  if (argc < 2) {
    kp::io::error("Usage: cylinder <config.yaml>");
    return 1;
  }

  try {
    io::LBMConfig lbm_config;
    lbm_config.load(argv[1]);
    YAML::Node yaml_node = YAML::LoadFile(argv[1]);
    if (!yaml_node["Zones"]) {
      throw std::runtime_error("No Zones found in config.");
    }

    // 1. Find the main mesh zone for BoxBuilder sizing
    std::string main_stl_file;
    float pad_min_x = 0, pad_max_x = 0, pad_min_y = 0, pad_max_y = 0,
          pad_min_z = 0, pad_max_z = 0;

    for (const auto &zone : yaml_node["Zones"]) {
      if (zone["Type"].as<std::string>() == "Mesh" && zone["File"]) {
        main_stl_file = zone["File"].as<std::string>();
        pad_min_x =
            zone["PaddingMinX"] ? zone["PaddingMinX"].as<float>() : 0.0f;
        pad_max_x =
            zone["PaddingMaxX"] ? zone["PaddingMaxX"].as<float>() : 0.0f;
        pad_min_y =
            zone["PaddingMinY"] ? zone["PaddingMinY"].as<float>() : 0.0f;
        pad_max_y =
            zone["PaddingMaxY"] ? zone["PaddingMaxY"].as<float>() : 0.0f;
        pad_min_z =
            zone["PaddingMinZ"] ? zone["PaddingMinZ"].as<float>() : 0.0f;
        pad_max_z =
            zone["PaddingMaxZ"] ? zone["PaddingMaxZ"].as<float>() : 0.0f;
        break;
      }
    }

    if (main_stl_file.empty()) {
      throw std::runtime_error("A Mesh zone is required for auto-sizing.");
    }

    kp::io::message("Parsing main STL: " + main_stl_file +
                    " and extracting AABB...");
    auto geom = preprocessing::STLParser::parse_binary(main_stl_file);

    float dx_val =
        static_cast<float>(lbm_config.get_or<paramweave::DomainDxKey>(0.005));
    auto box = preprocessing::BoxBuilder::build_from_resolution(
        geom, dx_val, pad_min_x, pad_max_x, pad_min_y, pad_max_y, pad_min_z,
        pad_max_z);

    core::Index Nx = box.Nx;
    core::Index Ny = box.Ny;
    core::Index Nz = box.Nz;
    core::Vector<float, 3> domain_min = box.domain_min;
    core::Vector<float, 3> dx = box.dx;

    kp::io::message("Auto-sized Grid: " + std::to_string(Nx) + "x" +
                    std::to_string(Ny) + "x" + std::to_string(Nz));
    core::Index num_nodes = Nx * Ny * Nz;
    domain::PdfField<core::lattice::D3Q19> pdfs(num_nodes);
    domain::MacroField macro(num_nodes);
    domain::FlagField flag_field(num_nodes);
    domain::IndexLists index_lists;

    kp::io::message("Applying Zones to FlagField...");
    for (core::Index i = 0; i < num_nodes; ++i) {
      flag_field.set_flag(i, 1); // Default to fluid (1)
    }

    struct BoundInfo {
      uint8_t material_id;
      std::string type;
      core::Vector<float, 3> velocity;
    };
    std::vector<BoundInfo> boundary_infos;

    for (const auto &zone : yaml_node["Zones"]) {
      std::shared_ptr<preprocessing::IGeometryIndicator> indicator;
      if (zone["Type"].as<std::string>() == "Mesh") {
        auto stl = preprocessing::STLParser::parse_binary(
            zone["File"].as<std::string>());
        indicator =
            std::make_shared<preprocessing::MeshIndicator>(stl.triangles);
      } else if (zone["Type"].as<std::string>() == "Box") {
        auto zmin = zone["Min"];
        auto zmax = zone["Max"];
        core::Vector<float, 3> pmin{zmin[0].as<float>(), zmin[1].as<float>(),
                                    zmin[2].as<float>()};
        core::Vector<float, 3> pmax{zmax[0].as<float>(), zmax[1].as<float>(),
                                    zmax[2].as<float>()};
        indicator = std::make_shared<preprocessing::BoxIndicator>(pmin, pmax);
      }

      uint8_t mat_id = zone["MaterialID"].as<uint8_t>();
      std::string bnd_type = zone["Boundary"].as<std::string>();
      core::Vector<float, 3> vel{0, 0, 0};
      if (zone["Velocity"]) {
        vel = {zone["Velocity"][0].as<float>(), zone["Velocity"][1].as<float>(),
               zone["Velocity"][2].as<float>()};
      }
      boundary_infos.push_back({mat_id, bnd_type, vel});

      for (core::Index z = 0; z < Nz; ++z) {
        for (core::Index y = 0; y < Ny; ++y) {
          for (core::Index x = 0; x < Nx; ++x) {
            core::Vector<float, 3> p{
                domain_min[0] + static_cast<float>(x) * dx[0],
                domain_min[1] + static_cast<float>(y) * dx[1],
                domain_min[2] + static_cast<float>(z) * dx[2]};
            if (indicator->is_inside(p)) {
              core::Index idx = z * (Nx * Ny) + y * Nx + x;
              flag_field.set_flag(idx, mat_id);
            }
          }
        }
      }
    }

    // Build IndexLists from FlagField
    for (core::Index i = 0; i < num_nodes; ++i) {
      index_lists.add_node_material(i, flag_field.get_flag(i));
    }

    kp::io::message("Fluid nodes: " +
                    std::to_string(index_lists.get_material(1).size()));

    double u_lbm =
        lbm_config.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
    // Using explicit tau / Re scaling
    double Re = lbm_config.get<paramweave::PhysicsReKey>();
    // approximate L0 as cylinder diameter = 0.1
    double L_lbm = 0.1 / dx[0];
    double nu_lbm = u_lbm * L_lbm / Re;
    double tau = 3.0 * nu_lbm + 0.5;
    double omega = 1.0 / tau;
    kp::io::message("Lattice tau: " + std::to_string(tau));

    dynamics::collision::BgkDynamics<backend::CpuSerial, core::lattice::D3Q19>
        bgk(pdfs, macro, omega, Nx, Ny, Nz);

    pipeline::Scheduler scheduler;

    // Register boundaries dynamically
    for (const auto &bnd : boundary_infos) {
      auto indices = index_lists.get_material(bnd.material_id);
      if (bnd.type == "BounceBack") {
        auto bb = std::make_shared<
            boundaries::BounceBack<backend::CpuSerial, core::lattice::D3Q19>>(
            pdfs, indices, Nx, Ny, Nz);
        scheduler.add_sweep(std::make_shared<pipeline::BoundarySweep>(bb));
      } else if (bnd.type == "VelocityInlet") {
        core::Vector<core::real_t, 3> u_target{
            static_cast<core::real_t>(bnd.velocity[0]),
            static_cast<core::real_t>(bnd.velocity[1]),
            static_cast<core::real_t>(bnd.velocity[2])};
        auto inlet = std::make_shared<boundaries::EquilibriumVelocity<
            backend::CpuSerial, core::lattice::D3Q19>>(pdfs, macro, indices,
                                                       1.0f, u_target);
        scheduler.add_sweep(std::make_shared<pipeline::BoundarySweep>(inlet));
      } else if (bnd.type == "ZeroGradientOutlet") {
        auto outlet = std::make_shared<boundaries::ZeroGradientOutlet<
            backend::CpuSerial, core::lattice::D3Q19>>(pdfs, indices, 1, 0, 0,
                                                       Nx, Ny, Nz);
        scheduler.add_sweep(std::make_shared<pipeline::BoundarySweep>(outlet));
      }
    }

    scheduler.add_sweep(std::make_shared<pipeline::DynamicsSweep>(
        bgk, index_lists.get_material(1)));

    for (core::Index idx = 0; idx < num_nodes; ++idx) {
      for (int q = 0; q < core::lattice::D3Q19::Q; ++q) {
        core::real_t feq = dynamics::compute_feq<core::lattice::D3Q19>(
            q, 1.0, core::Vector<core::real_t, 3>{0.0, 0.0, 0.0});
        pdfs.f(idx, q, 0) = feq;
        pdfs.f(idx, q, 1) = feq;
      }
    }

    io::Exporter vtk_exporter(macro, Nx, Ny, Nz, dx[0], dx[1], dx[2]);

    auto max_steps = lbm_config.get_or<paramweave::ExecutionMaxstepsKey>(100);
    auto log_interval =
        lbm_config.get_or<paramweave::ExecutionLogintervalKey>(20);

    for (int64_t step = 0; step <= max_steps; ++step) {
      if (step > 0)
        scheduler.execute_step();
      if (step % log_interval == 0) {
        vtk_exporter.write_vtk(
            "cylinder_3d_step_" + std::to_string(step) + ".vtk", true);
        kp::io::message("Step " + std::to_string(step) + " running...");
      }
    }
    kp::io::message("Simulation finished normally.");

  } catch (const std::exception &e) {
    kp::io::error(std::string("Fatal error: ") + e.what());
    return 1;
  }
  return 0;
}
