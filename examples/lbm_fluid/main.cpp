#include <OpenCAL/OpenCAL.hpp>
#include <chrono>
#include <fstream>
#include <iostream>

using namespace OpenCAL;
using namespace OpenCAL::Discrete;

// D2Q9 Parameters
constexpr int ROWS = 200;
constexpr int COLS = 200;
constexpr int STEPS = 100000;
constexpr int OUTPUT_FREQ = 10000;
constexpr double TAU = 1.0;
constexpr double U_LID = 0.1; // Velocity of the top wall

// D2Q9 Lattice Directions and Weights
const int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
const int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
const double w[9] = {4.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0, 1.0 / 9.0,
                     1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};
const int opp[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};

struct LBMRule {
  std::array<std::shared_ptr<Substate<double, 2>>, 9> f;
  std::shared_ptr<Substate<double, 2>> rho;
  std::shared_ptr<Substate<double, 2>> ux;
  std::shared_ptr<Substate<double, 2>> uy;
  std::shared_ptr<Substate<int8_t, 2>> is_wall;

  void operator()(Model<2> *m, std::size_t idx) const {
    if (is_wall->get(idx)) {
      return; // Walls do not update
    }

    double local_rho = 0.0;
    double local_ux = 0.0;
    double local_uy = 0.0;
    double f_in[9];

    // 1. Pull streaming & Bounce-back
    for (int i = 0; i < 9; ++i) {
      // The memory offset was registered as (-cy[i], -cx[i]), so it points to
      // the source cell.
      std::size_t n_idx = idx + m->getNeighborhood().getMemoryOffset(i);

      if (is_wall->get(n_idx)) {
        // Bounce-back: particle comes back from the wall (take from our own
        // cell, opposite direction)
        f_in[i] = f[opp[i]]->get(idx);

        // Add momentum if bouncing from the moving lid (assuming lid is at row
        // == 0) We must check if the neighbor is actually the top wall. We know
        // Moving wall momentum exchange
        auto n_coord = m->getDomain()->getCoord(n_idx);
        if (n_coord[0] == 0) { // Top wall
          f_in[i] += 6.0 * w[i] * (cx[i] * U_LID);
        }
      } else {
        // Normal streaming: pull from neighbor
        f_in[i] = f[i]->get(n_idx);
      }
    }

    // 2. Compute macroscopic variables
    for (int i = 0; i < 9; ++i) {
      local_rho += f_in[i];
      local_ux += f_in[i] * cx[i];
      local_uy += f_in[i] * cy[i];
    }
    if (local_rho <= 0.0 || std::isnan(local_rho)) {
      // Unstable!
      local_rho = 1.0;
      local_ux = 0.0;
      local_uy = 0.0;
    } else {
      local_ux /= local_rho;
      local_uy /= local_rho;
    }

    // 3. Collision and write to next buffer
    for (int i = 0; i < 9; ++i) {
      double cu = cx[i] * local_ux + cy[i] * local_uy;
      double u2 = local_ux * local_ux + local_uy * local_uy;
      double feq =
          w[i] * local_rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);

      double f_out = f_in[i] - (f_in[i] - feq) / TAU;
      f[i]->set(idx, f_out);
    }

    rho->set(idx, local_rho);
    ux->set(idx, local_ux);
    uy->set(idx, local_uy);
  }
};

void saveVTK(int step, const std::shared_ptr<Substate<double, 2>> &ux,
             const std::shared_ptr<Substate<double, 2>> &uy,
             const std::shared_ptr<Substate<int8_t, 2>> &is_wall,
             const Domain<2> *domain) {
  char filename[256];
  snprintf(filename, sizeof(filename), "lbm_fluid_%05d.vtk", step);
  std::ofstream out(filename);

  out << "# vtk DataFile Version 3.0\n";
  out << "LBM Fluid Velocity Field\n";
  out << "ASCII\n";
  out << "DATASET STRUCTURED_POINTS\n";
  out << "DIMENSIONS " << COLS << " " << ROWS << " 1\n";
  out << "ORIGIN 0 0 0\n";
  out << "SPACING 1 1 1\n";
  out << "POINT_DATA " << ROWS * COLS << "\n";
  out << "VECTORS velocity double\n";

  // VTK structured points output (Y is reversed usually for viewing, but we'll
  // dump directly)
  for (int i = 0; i < ROWS; ++i) {
    for (int j = 0; j < COLS; ++j) {
      auto opt_idx = domain->getIndexFlat({i, j});
      if (!opt_idx)
        continue;
      std::size_t idx = *opt_idx;
      if (is_wall->get(idx)) {
        out << "0.0 0.0 0.0\n";
      } else {
        out << ux->get(idx) << " " << uy->get(idx) << " 0.0\n";
      }
    }
  }
  out.close();
}

int main() {
  std::cout << "=== LBM D2Q9 Lid-Driven Cavity (OpenCAL++) ===" << std::endl;

  auto domain = std::make_unique<Domain2D>(ROWS, COLS);
  const Domain2D *raw_domain = domain.get();

  std::vector<Coordinate2D> offsets;
  for (int i = 0; i < 9; ++i) {
    // Offset to the *source* cell from which particles moving in direction i
    // come from
    offsets.push_back(Coordinate2D(-cy[i], -cx[i]));
  }
  Neighborhood2D neigh(offsets);

  Model2D model(std::move(domain), neigh, BoundaryCondition::Flat);

  // Initialize substates
  LBMRule rule;
  rule.rho = std::make_shared<Substate<double, 2>>(raw_domain);
  rule.ux = std::make_shared<Substate<double, 2>>(raw_domain);
  rule.uy = std::make_shared<Substate<double, 2>>(raw_domain);
  rule.is_wall = std::make_shared<Substate<int8_t, 2>>(raw_domain);

  model.addSubstate(rule.rho);
  model.addSubstate(rule.ux);
  model.addSubstate(rule.uy);
  // Do NOT add is_wall to model. It is constant. Swapping it would overwrite it
  // with uninitialized memory.

  for (int i = 0; i < 9; ++i) {
    rule.f[i] = std::make_shared<Substate<double, 2>>(raw_domain);
    model.addSubstate(rule.f[i]);
  }

  // Set initial conditions
  for (int i = 0; i < ROWS; ++i) {
    for (int j = 0; j < COLS; ++j) {
      auto opt_idx = raw_domain->getIndexFlat({i, j});
      if (!opt_idx)
        continue;
      std::size_t idx = *opt_idx;

      // Set walls
      if (i == 0 || i == ROWS - 1 || j == 0 || j == COLS - 1) {
        rule.is_wall->setCurrentUnsafe(idx, 1);
        rule.is_wall->set(idx, 1);
      } else {
        rule.is_wall->setCurrentUnsafe(idx, 0);
        rule.is_wall->set(idx, 0);
      }

      // Init macroscopic
      rule.rho->setCurrentUnsafe(idx, 1.0);
      rule.rho->set(idx, 1.0);
      rule.ux->setCurrentUnsafe(idx, 0.0);
      rule.ux->set(idx, 0.0);
      rule.uy->setCurrentUnsafe(idx, 0.0);
      rule.uy->set(idx, 0.0);

      // Init distribution functions to equilibrium
      for (int k = 0; k < 9; ++k) {
        rule.f[k]->setCurrentUnsafe(idx, w[k] * 1.0); // Assuming u=0 initially
        rule.f[k]->set(idx, w[k] * 1.0);
      }
    }
  }

  auto executor = std::make_unique<OmpExecutor<2>>(&model);
  Simulation<OmpExecutor<2>> sim(std::move(executor));

  sim.setPostStepHook([&](int step) {
    if (step % OUTPUT_FREQ == 0) {
      std::cout << "Step " << step << " / " << STEPS << std::endl;
      saveVTK(step, rule.ux, rule.uy, rule.is_wall, raw_domain);
    }
  });

  std::cout << "Running Simulation..." << std::endl;
  auto t_start = std::chrono::high_resolution_clock::now();

  saveVTK(0, rule.ux, rule.uy, rule.is_wall, raw_domain);
  sim.run(STEPS, rule);
  saveVTK(STEPS, rule.ux, rule.uy, rule.is_wall, raw_domain);

  auto t_end = std::chrono::high_resolution_clock::now();
  double elapsed = std::chrono::duration<double>(t_end - t_start).count();
  std::cout << "Simulation completed in " << elapsed << " seconds."
            << std::endl;

  return 0;
}
