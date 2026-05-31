#ifndef OPENCAL_STUDIO_SCIDDICAT_MODEL_HPP
#define OPENCAL_STUDIO_SCIDDICAT_MODEL_HPP

#include "../IStudioModel.hpp"
#include <OpenCAL/OpenCAL.hpp>
#include <OpenCAL/discrete/models/SciddicaT.hpp>
#include <memory>
#include <iostream>
#include <array>
#include <fstream>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

namespace OpenCAL_Studio {

class SciddicaTModel : public IStudioModel {
public:
    SciddicaTModel() : p_r(0.5f), p_epsilon(0.001f), render_type(1) {}

    std::string getModelName() const override {
        return "SciddicaT (Debris Flow)";
    }

    std::string getModelDescription() const override {
        return "Simulates superficial flow over a Digital Elevation Model (DEM) using minimization of differences.";
    }

    std::vector<Parameter> getParameters() override {
        std::vector<Parameter> params;
        params.push_back(Parameter::createFloat("Relaxation Rate (r)", &p_r, 0.0f, 1.0f));
        params.push_back(Parameter::createFloat("Threshold (epsilon)", &p_epsilon, 0.0001f, 0.1f));
        params.push_back(Parameter::createInt("Render Data (0=Terrain, 1=Debris)", &render_type, 0, 1));
        return params;
    }

    void init() override {
        const int ROWS = 610;
        const int COLS = 496;

        domain = std::make_unique<Domain2D>(ROWS, COLS);
        const Domain2D* raw_domain = domain.get();
        auto neighborhood_v = PredefinedNeighborhoods::createVonNeumann2D();
        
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

        auto executor = std::make_unique<OmpExecutor<2>>(model.get());
        simulation = std::make_unique<Simulation<OmpExecutor<2>>>(std::move(executor));

        // Steering
        simulation->setPostStepHook([this](int step) {
            (void)step;
            // Note: flow buffers (f) no longer need to be reset to 0.0 here,
            // because FlowRule handles resetting flows to 0.0 for inactive cells.
        });
    }

    void resetModel() override {
        std::string data_dir = "./tests/testData/sciddicaT-data";
        
        std::ifstream test_f(data_dir + "/dem.txt");
        if (!test_f.good()) {
            data_dir = "../../../../../tests/testData/sciddicaT-data";
            std::ifstream test_f2(data_dir + "/dem.txt");
            if (!test_f2.good()) {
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
            OpenCAL::Models::Discrete::SciddicaT::Parameters<double> params{static_cast<double>(p_r), static_cast<double>(p_epsilon)};
            OpenCAL::Models::Discrete::SciddicaT::State<double> state{z, h, f};
            
            OpenCAL::Models::Discrete::SciddicaT::FlowRule<double> flow_rule{&state, &params};
            OpenCAL::Models::Discrete::SciddicaT::WidthRule<double> width_rule{&state};
            simulation->run(1, flow_rule, width_rule);
        }
    }

    void pushRenderData(RenderBuffer& buffer) override {
        int ROWS = model->getDomain()->getExtent(0);
        int COLS = model->getDomain()->getExtent(1);
        
        std::vector<float> float_data(ROWS * COLS);
        double max_val = 0.0001;
        
        if (render_type == 1) { 
            for (int i = 0; i < ROWS; ++i) {
                for (int j = 0; j < COLS; ++j) {
                    auto idx = model->getDomain()->getIndexFlat(Coordinate2D(i, j)).value();
                    double v = h->get(idx);
                    if (v > max_val) max_val = v;
                }
            }
        } else { 
            for (int i = 0; i < ROWS; ++i) {
                for (int j = 0; j < COLS; ++j) {
                    auto idx = model->getDomain()->getIndexFlat(Coordinate2D(i, j)).value();
                    double v = z->get(idx);
                    if (v > max_val) max_val = v;
                }
            }
        }

        for (int i = 0; i < ROWS; ++i) {
            for (int j = 0; j < COLS; ++j) {
                auto idx = model->getDomain()->getIndexFlat(Coordinate2D(i, j)).value();
                double v = (render_type == 1) ? h->get(idx) : z->get(idx);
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
    std::unique_ptr<Simulation<OmpExecutor<2>>> simulation;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_SCIDDICAT_MODEL_HPP
