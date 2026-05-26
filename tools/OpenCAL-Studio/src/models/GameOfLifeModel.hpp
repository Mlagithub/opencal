#ifndef OPENCAL_STUDIO_GAMEOFLIFE_MODEL_HPP
#define OPENCAL_STUDIO_GAMEOFLIFE_MODEL_HPP

#include "../IStudioModel.hpp"
#include <OpenCAL/OpenCAL.hpp>
#include <memory>

using namespace OpenCAL;

namespace OpenCAL_Studio {

class GameOfLifeModel : public IStudioModel {
public:
    GameOfLifeModel() : spawn_probability(10) {
    }

    std::string getModelName() const override {
        return "Conway's Game of Life";
    }

    std::string getModelDescription() const override {
        return "The classic cellular automaton created by John Conway. Uses Moore neighborhood. State is 0 or 1.";
    }

    std::vector<Parameter> getParameters() override {
        std::vector<Parameter> params;
        params.push_back(Parameter::createInt("Spawn Probability (1 in X)", &spawn_probability, 1, 100));
        return params;
    }

    void init() override {
        domain = std::make_unique<Domain<2>>(200, 200);
        neighborhood = std::make_unique<Neighborhood<2>>(PredefinedNeighborhoods::createMoore2D());
        model = std::make_unique<Model<2>>(std::make_unique<Domain<2>>(*domain), *neighborhood);

        q_state = std::make_shared<Substate<int, 2>>(model->getDomain());
        model->addSubstate(q_state);

        model->addTransitionFunction([this](Model<2>* ca, const Coordinate<2>& coord) {
            this->life2D_transition(ca, coord);
        });

        std::unique_ptr<Executor<2>> exec = std::make_unique<OmpExecutor<2>>(model.get());
        simulation = std::make_unique<Simulation<2>>(std::move(exec));

        resetModel();
    }

    void resetModel() override {
        q_state->init(0);
        
        int prob = spawn_probability;
        if (prob <= 0) prob = 1;
        
        int rows = model->getDomain()->getExtent(0);
        int cols = model->getDomain()->getExtent(1);
        
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                if (rand() % prob == 0) {
                    auto idx = model->getDomain()->getIndexFlat({i, j});
                    if (idx) {
                        q_state->setCurrentUnsafe(*idx, 1);
                        q_state->set(*idx, 1);
                    }
                }
            }
        }
    }

    void step() override {
        if (simulation) {
            simulation->run(1);
        }
    }

    void pushRenderData(RenderBuffer& buffer) override {
        int rows = model->getDomain()->getExtent(0);
        int cols = model->getDomain()->getExtent(1);
        
        std::vector<float> float_data(rows * cols);
        
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                auto idx = model->getDomain()->getIndexFlat({i, j});
                if (idx) {
                    int p_idx = (i * cols + j);
                    int val = q_state->get(*idx);
                    float_data[p_idx] = val > 0 ? 1.0f : 0.0f;
                }
            }
        }
        
        buffer.write(float_data, cols, rows);
    }

private:
    void life2D_transition(Model<2>* ca, const Coordinate<2>& coord) {
        int sum = 0;
        const auto& neigh = ca->getNeighborhood();
        auto d = ca->getDomain();
        auto my_idx = d->getIndexFlat(coord);
        if (!my_idx) return;

        for (int n = 1; n < neigh.size(); n++) {
            auto offset = neigh.getOffset(n);
            Coordinate<2> n_coord = {coord[0] + offset[0], coord[1] + offset[1]};
            
            auto n_idx = d->getIndexFlat(n_coord);
            if (n_idx) {
                sum += q_state->get(*n_idx);
            }
        }
        int me = q_state->get(*my_idx);
        q_state->set(*my_idx, (sum == 3 || (sum == 2 && me == 1)) ? 1 : 0);
    }

    int spawn_probability;

    std::unique_ptr<Domain<2>> domain;
    std::unique_ptr<Neighborhood<2>> neighborhood;
    std::unique_ptr<Model<2>> model;
    std::shared_ptr<Substate<int, 2>> q_state;
    std::unique_ptr<Simulation<2>> simulation;
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_GAMEOFLIFE_MODEL_HPP
