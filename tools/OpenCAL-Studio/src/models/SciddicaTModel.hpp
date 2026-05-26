#ifndef OPENCAL_STUDIO_SCIDDICAT_MODEL_HPP
#define OPENCAL_STUDIO_SCIDDICAT_MODEL_HPP

#include "../IStudioModel.hpp"
#include <OpenCAL/OpenCAL.hpp>
#include <memory>
#include <iostream>
#include <array>
#include <fstream>

using namespace OpenCAL;

namespace OpenCAL_Studio {

class SciddicaTModel : public IStudioModel {
public:
    SciddicaTModel() : p_r(0.5f), p_epsilon(0.001f), render_type(1) {
        // render_type: 0 = Altitude(z), 1 = Debris Thickness(h)
    }

    std::string getModelName() const override {
        return "SciddicaT (Debris Flow)";
    }

    std::string getModelDescription() const override {
        return "Simulates superficial flow over a Digital Elevation Model (DEM) using minimization of differences.";
    }

    std::vector<Parameter> getParameters() override {
        std::vector<Parameter> params;
        // P_R: relaxation rate, typical [0.0, 1.0]
        params.push_back(Parameter::createFloat("Relaxation Rate (r)", &p_r, 0.0f, 1.0f));
        // P_EPSILON: threshold
        params.push_back(Parameter::createFloat("Threshold (epsilon)", &p_epsilon, 0.0001f, 0.1f));
        // Render Type
        params.push_back(Parameter::createInt("Render Data (0=Terrain, 1=Debris)", &render_type, 0, 1));
        return params;
    }

    void init() override {
        const int ROWS = 610;
        const int COLS = 496;

        domain = std::make_unique<Domain2D>(ROWS, COLS);
        const Domain2D* raw_domain = domain.get();
        auto neighborhood_v = PredefinedNeighborhoods::createVonNeumann2D();
        
        // Toroidal isn't strictly necessary for debris flow, but using it to match original
        model = std::make_unique<Model2D>(std::move(domain), neighborhood_v, BoundaryCondition::Toroidal);

        z = std::make_shared<Substate<double, 2>>(raw_domain);
        h = std::make_shared<Substate<double, 2>>(raw_domain);
        for (int n = 0; n < 4; ++n) {
            f[n] = std::make_shared<Substate<double, 2>>(raw_domain);
            f[n]->init(0.0);
        }

        resetModel();

        model->addSubstate(z);
        model->addSubstate(h);
        for (int n = 0; n < 4; ++n) {
            model->addSubstate(f[n]);
        }

        // 3a. Flow computation
        model->addTransitionFunction([&](Model2D* m, const Coordinate2D& coord) {
            auto idx = m->getDomain()->getIndexToroidal(coord);
            double h_val = h->get(idx);

            if (h_val <= p_epsilon)
                return;

            int sizeof_X = static_cast<int>(m->getNeighborhood().size());
            bool eliminated_cells[5] = {false, false, false, false, false};
            double u[5];

            double mass = h_val - p_epsilon;
            u[0] = z->get(idx) + p_epsilon;

            for (int n = 1; n < sizeof_X; ++n) {
                auto neighbor_coord = coord + m->getNeighborhood().getOffset(n);
                auto n_idx = m->getDomain()->getIndex(neighbor_coord, m->getBoundaryCondition());
                if (n_idx) {
                    u[n] = z->get(*n_idx) + h->get(*n_idx);
                } else {
                    u[n] = u[0];
                    eliminated_cells[n] = true;
                }
            }

            bool again;
            do {
                again = false;
                double average = mass;
                int cells_count = 0;

                for (int n = 0; n < sizeof_X; ++n) {
                    if (!eliminated_cells[n]) {
                        average += u[n];
                        cells_count++;
                    }
                }

                if (cells_count != 0)
                    average /= cells_count;

                for (int n = 0; n < sizeof_X; ++n) {
                    if ((average <= u[n]) && (!eliminated_cells[n])) {
                        eliminated_cells[n] = true;
                        again = true;
                    }
                }
            } while (again);

            double average = mass;
            int cells_count = 0;
            for (int n = 0; n < sizeof_X; ++n) {
                if (!eliminated_cells[n]) {
                    average += u[n];
                    cells_count++;
                }
            }
            if (cells_count != 0)
                average /= cells_count;

            for (int n = 1; n < sizeof_X; ++n) {
                if (eliminated_cells[n])
                    f[n - 1]->set(idx, 0.0);
                else
                    f[n - 1]->set(idx, (average - u[n]) * p_r);
            }
        });

        // 3b. Width update
        model->addTransitionFunction([&](Model2D* m, const Coordinate2D& coord) {
            auto idx = m->getDomain()->getIndexToroidal(coord);
            int sizeof_X = static_cast<int>(m->getNeighborhood().size());
            double h_next = h->get(idx);

            for (int n = 1; n < sizeof_X; ++n) {
                auto neighbor_coord = coord + m->getNeighborhood().getOffset(n);
                auto n_idx = m->getDomain()->getIndex(neighbor_coord, m->getBoundaryCondition());

                double inflow = 0.0;
                if (n_idx) {
                    inflow = f[4 - n]->get(*n_idx);
                }
                double outflow = f[n - 1]->get(idx);

                h_next += inflow - outflow;
            }

            h->set(idx, h_next);
        });

        auto executor = std::make_unique<OmpExecutor<2>>(model.get());
        simulation = std::make_unique<Simulation<2>>(std::move(executor));

        // Steering
        simulation->setPostStepHook([&](int step) {
            (void)step;
            for (int n = 0; n < 4; ++n) {
                f[n]->init(0.0);
            }
        });
    }

    void resetModel() override {
        // Try multiple paths depending on where the user runs the executable from
        std::string data_dir = "./tests/testData/sciddicaT-data";
        
        // If it doesn't exist in the current directory (repo root), fallback to relative to executable
        std::ifstream test_f(data_dir + "/dem.txt");
        if (test_f.good()) {
            // Path is good
        } else {
            data_dir = "../../../../../tests/testData/sciddicaT-data";
            std::ifstream test_f2(data_dir + "/dem.txt");
            if (test_f2.good()) {
                // Path is good
            } else {
                data_dir = "../../../../tests/testData/sciddicaT-data";
            }
        }

        std::string dem_path = data_dir + "/dem.txt";
        std::string source_path = data_dir + "/source.txt";

        try {
            loadSubstate2D(*z, *(model->getDomain()), dem_path);
            loadSubstate2D(*h, *(model->getDomain()), source_path);

            int ROWS = model->getDomain()->getExtent(0);
            int COLS = model->getDomain()->getExtent(1);

            for (int i = 0; i < ROWS; ++i) {
                for (int j = 0; j < COLS; ++j) {
                    auto idx = model->getDomain()->getIndexFlat(Coordinate2D(i, j)).value();
                    double hv = h->get(idx);
                    if (hv > 0.0) {
                        double zv = z->get(idx);
                        z->setCurrentUnsafe(idx, zv - hv);
                        z->set(idx, zv - hv);
                    }
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "SciddicaT init error: " << e.what() << std::endl;
        }
        
        for (int n = 0; n < 4; ++n) {
            f[n]->init(0.0);
        }
    }

    void step() override {
        if (simulation) {
            simulation->run(1);
        }
    }

    void pushRenderData(RenderBuffer& buffer) override {
        int ROWS = model->getDomain()->getExtent(0);
        int COLS = model->getDomain()->getExtent(1);
        
        std::vector<float> float_data(ROWS * COLS);
        
        // Find max value to normalize correctly for visualization
        double max_val = 0.0001;
        
        if (render_type == 1) { // Debris thickness
            for (int i = 0; i < ROWS; ++i) {
                for (int j = 0; j < COLS; ++j) {
                    auto idx = model->getDomain()->getIndexFlat(Coordinate2D(i, j)).value();
                    double v = h->get(idx);
                    if (v > max_val) max_val = v;
                }
            }
        } else { // Terrain
            for (int i = 0; i < ROWS; ++i) {
                for (int j = 0; j < COLS; ++j) {
                    auto idx = model->getDomain()->getIndexFlat(Coordinate2D(i, j)).value();
                    double v = z->get(idx);
                    if (v > max_val) max_val = v;
                }
            }
        }

        // Output normalized values
        for (int i = 0; i < ROWS; ++i) {
            for (int j = 0; j < COLS; ++j) {
                auto idx = model->getDomain()->getIndexFlat(Coordinate2D(i, j)).value();
                double v = (render_type == 1) ? h->get(idx) : z->get(idx);
                // Simple threshold for visual clarity of debris
                if (render_type == 1 && v < 0.001) v = 0.0;
                
                int p_idx = (i * COLS + j);
                float_data[p_idx] = static_cast<float>(v / max_val);
            }
        }
        
        buffer.write(float_data, COLS, ROWS);
    }

private:
    float p_r;
    float p_epsilon;
    int render_type;

    std::unique_ptr<Domain2D> domain;
    std::unique_ptr<Model2D> model;
    std::shared_ptr<Substate<double, 2>> z;
    std::shared_ptr<Substate<double, 2>> h;
    std::array<std::shared_ptr<Substate<double, 2>>, 4> f;
    std::unique_ptr<Simulation<2>> simulation;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_SCIDDICAT_MODEL_HPP
