#ifndef OPENCAL_MODELS_GAMEOFLIFE_HPP
#define OPENCAL_MODELS_GAMEOFLIFE_HPP

#include <OpenCAL/discrete/core/model.hpp>
#include <OpenCAL/discrete/core/substate.hpp>
#include <memory>

namespace OpenCAL::Models::Discrete::GameOfLife {
using namespace OpenCAL::Discrete;

template <std::size_t Dim = 2>
struct State {
    std::shared_ptr<Substate<int, Dim>> q;
};

template <std::size_t Dim = 2>
struct TransitionRule {
    State<Dim>* state;

    void operator()(Model<Dim>* m, std::size_t idx) const {
        int sum = 0;
        const auto& neigh = m->getNeighborhood();

        // Moore neighborhood, index 0 is center
        for (std::size_t n = 1; n < neigh.size(); n++) {
            auto n_idx = idx + neigh.getMemoryOffset(n);
            sum += state->q->get(n_idx);
        }
        
        int me = state->q->get(idx);
        int next_state = (sum == 3 || (sum == 2 && me == 1)) ? 1 : 0;
        
        state->q->set(idx, next_state);

        // Active cells optimization: activate neighbors if state changed
        if (next_state != me && m->getActiveCellsTracker()) {
            m->getActiveCellsTracker()->add(idx); // self
            for (std::size_t i = 1; i < neigh.size(); ++i) {
                auto n_idx2 = idx + neigh.getMemoryOffset(i);
                m->getActiveCellsTracker()->add(n_idx2);
            }
        }
    }
};

} // namespace OpenCAL::Models::Discrete::GameOfLife

#endif // OPENCAL_MODELS_GAMEOFLIFE_HPP
