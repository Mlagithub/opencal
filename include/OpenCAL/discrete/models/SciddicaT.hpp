#ifndef OPENCAL_MODELS_SCIDDICAT_HPP
#define OPENCAL_MODELS_SCIDDICAT_HPP

#include <OpenCAL/discrete/core/model.hpp>
#include <OpenCAL/discrete/core/substate.hpp>
#include <memory>
#include <array>

namespace OpenCAL::Models::Discrete::SciddicaT {
using namespace OpenCAL::Discrete;

template <typename T = double>
struct Parameters {
    T p_r = 0.5;
    T p_epsilon = 0.001;
};

template <typename T = double>
struct State {
    std::shared_ptr<Substate<T, 2>> z;
    std::shared_ptr<Substate<T, 2>> h;
    std::array<std::shared_ptr<Substate<T, 2>>, 4> f;
};

template <typename T = double>
struct FlowRule {
    State<T>* state;
    Parameters<T>* params;

    void operator()(Model<2>* m, std::size_t idx) const {
        T h_val = state->h->get(idx);

        if (h_val <= params->p_epsilon)
            return;

        int sizeof_X = static_cast<int>(m->getNeighborhood().size());
        bool eliminated_cells[5] = {false, false, false, false, false};
        T u[5];

        T mass = h_val - params->p_epsilon;
        u[0] = state->z->get(idx) + params->p_epsilon;

        for (int n = 1; n < sizeof_X; ++n) {
            auto n_idx = idx + m->getNeighborhood().getMemoryOffset(n);
            u[n] = state->z->get(n_idx) + state->h->get(n_idx);
        }

        bool again;
        do {
            again = false;
            T average = mass;
            int cells_count = 0;

            for (int n = 0; n < sizeof_X; ++n) {
                if (!eliminated_cells[n]) {
                    average += u[n];
                    cells_count++;
                }
            }

            if (cells_count != 0) average /= cells_count;

            for (int n = 0; n < sizeof_X; ++n) {
                if ((average <= u[n]) && (!eliminated_cells[n])) {
                    eliminated_cells[n] = true;
                    again = true;
                }
            }
        } while (again);

        T average = mass;
        int cells_count = 0;
        for (int n = 0; n < sizeof_X; ++n) {
            if (!eliminated_cells[n]) {
                average += u[n];
                cells_count++;
            }
        }
        if (cells_count != 0) average /= cells_count;

        for (int n = 1; n < sizeof_X; ++n) {
            if (eliminated_cells[n])
                state->f[n - 1]->set(idx, 0.0);
            else
                state->f[n - 1]->set(idx, (average - u[n]) * params->p_r);
        }
    }
};

template <typename T = double>
struct WidthRule {
    State<T>* state;

    void operator()(Model<2>* m, std::size_t idx) const {
        int sizeof_X = static_cast<int>(m->getNeighborhood().size());
        T h_next = state->h->get(idx);

        for (int n = 1; n < sizeof_X; ++n) {
            auto n_idx = idx + m->getNeighborhood().getMemoryOffset(n);

            T inflow = state->f[4 - n]->get(n_idx);
            T outflow = state->f[n - 1]->get(idx);

            h_next += inflow - outflow;
        }

        state->h->set(idx, h_next);
    }
};

} // namespace OpenCAL::Models::Discrete::SciddicaT

#endif // OPENCAL_MODELS_SCIDDICAT_HPP
