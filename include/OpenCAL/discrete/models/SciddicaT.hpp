#ifndef OPENCAL_MODELS_SCIDDICAT_HPP
#define OPENCAL_MODELS_SCIDDICAT_HPP

#include <OpenCAL/discrete/core/model.hpp>
#include <OpenCAL/discrete/core/substate.hpp>
#include <memory>
#include <array>
#include <vector>
#include <mutex>
#include <stdexcept>

namespace OpenCAL::Models::Discrete::SciddicaT {
using namespace OpenCAL::Discrete;

template <typename T = double>
struct Parameters {
    T p_r = 0.5;
    T p_epsilon = 0.001;
};

template <typename T = double, std::size_t Dim = 2>
struct State {
    std::shared_ptr<Substate<T, Dim>> z;
    std::shared_ptr<Substate<T, Dim>> h;
    std::vector<std::shared_ptr<Substate<T, Dim>>> f;

    State() = default;

    State(std::shared_ptr<Substate<T, Dim>> z_val,
          std::shared_ptr<Substate<T, Dim>> h_val,
          std::vector<std::shared_ptr<Substate<T, Dim>>> f_val)
        : z(z_val), h(h_val), f(std::move(f_val)) {}

    template <std::size_t N>
    State(std::shared_ptr<Substate<T, Dim>> z_val,
          std::shared_ptr<Substate<T, Dim>> h_val,
          const std::array<std::shared_ptr<Substate<T, Dim>>, N>& f_val)
        : z(z_val), h(h_val), f(f_val.begin(), f_val.end()) {}
};

template <typename T = double, std::size_t Dim = 2>
struct FlowRule {
    State<T, Dim> state;
    Parameters<T> params;

    FlowRule(const State<T, Dim>* s, const Parameters<T>* p)
        : state(*s), params(*p) {}

    FlowRule(State<T, Dim> s, Parameters<T> p)
        : state(std::move(s)), params(p) {}

    void operator()(Model<Dim>* m, std::size_t idx) const {
        T h_val = state.h->get(idx);
        std::size_t sizeof_X = m->getNeighborhood().size();

        if (state.f.size() < sizeof_X - 1) {
            throw std::runtime_error("State flow substates size must be at least neighborhood size minus one");
        }

        if (h_val <= params.p_epsilon) {
            for (std::size_t n = 1; n < sizeof_X; ++n) {
                state.f[n - 1]->set(idx, 0.0);
            }
            return;
        }

        std::vector<char> eliminated_cells(sizeof_X, 0);
        std::vector<T> u(sizeof_X);

        T mass = h_val - params.p_epsilon;
        u[0] = state.z->get(idx) + params.p_epsilon;

        for (std::size_t n = 1; n < sizeof_X; ++n) {
            auto n_idx = idx + m->getNeighborhood().getMemoryOffset(n);
            u[n] = state.z->get(n_idx) + state.h->get(n_idx);
        }

        bool again;
        do {
            again = false;
            T average = mass;
            int cells_count = 0;

            for (std::size_t n = 0; n < sizeof_X; ++n) {
                if (!eliminated_cells[n]) {
                    average += u[n];
                    cells_count++;
                }
            }

            if (cells_count != 0) average /= cells_count;

            for (std::size_t n = 0; n < sizeof_X; ++n) {
                if ((average <= u[n]) && (!eliminated_cells[n])) {
                    eliminated_cells[n] = 1;
                    again = true;
                }
            }
        } while (again);

        T average = mass;
        int cells_count = 0;
        for (std::size_t n = 0; n < sizeof_X; ++n) {
            if (!eliminated_cells[n]) {
                average += u[n];
                cells_count++;
            }
        }
        if (cells_count != 0) average /= cells_count;

        for (std::size_t n = 1; n < sizeof_X; ++n) {
            if (eliminated_cells[n])
                state.f[n - 1]->set(idx, 0.0);
            else
                state.f[n - 1]->set(idx, (average - u[n]) * params.p_r);
        }
    }
};

template <typename T = double, std::size_t Dim = 2>
struct WidthRule {
    State<T, Dim> state;
    mutable std::vector<int> opposite_neighbor_idx;
    mutable std::once_flag init_flag;

    WidthRule(const State<T, Dim>* s) : state(*s) {}
    WidthRule(State<T, Dim> s) : state(std::move(s)) {}

    void operator()(Model<Dim>* m, std::size_t idx) const {
        std::size_t sizeof_X = m->getNeighborhood().size();

        std::call_once(init_flag, [this, m, sizeof_X]() {
            opposite_neighbor_idx.resize(sizeof_X, -1);
            const auto& neigh = m->getNeighborhood();
            Coordinate<Dim> zero_coord;
            for (std::size_t n = 1; n < sizeof_X; ++n) {
                auto opp_offset = zero_coord - neigh.getOffset(n);
                for (std::size_t i = 1; i < sizeof_X; ++i) {
                    if (neigh.getOffset(i) == opp_offset) {
                        opposite_neighbor_idx[n] = static_cast<int>(i);
                        break;
                    }
                }
            }
        });

        T h_next = state.h->get(idx);

        for (std::size_t n = 1; n < sizeof_X; ++n) {
            auto n_idx = idx + m->getNeighborhood().getMemoryOffset(n);

            int opp_n = opposite_neighbor_idx[n];
            T inflow = 0.0;
            if (opp_n != -1) {
                inflow = state.f[opp_n - 1]->get(n_idx);
            }
            T outflow = state.f[n - 1]->get(idx);

            h_next += inflow - outflow;
        }

        state.h->set(idx, h_next);
    }
};

} // namespace OpenCAL::Models::Discrete::SciddicaT

#endif // OPENCAL_MODELS_SCIDDICAT_HPP
