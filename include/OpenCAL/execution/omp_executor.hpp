#ifndef OPENCAL_CPP_EXECUTION_OMP_EXECUTOR_HPP
#define OPENCAL_CPP_EXECUTION_OMP_EXECUTOR_HPP

#include "executor.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace OpenCAL {

/**
 * @brief OpenMP Executor: Runs the simulation sequentially over the entire domain
 *        but parallelizes the grid loop using OpenMP threads.
 */
template <std::size_t Dim>
class OmpExecutor : public Executor<Dim> {
public:
    explicit OmpExecutor(Model<Dim>* m) : Executor<Dim>(m) {}

    void run(int steps) override {
        if (!this->model || !this->model->getDomain()) return;

        long long domain_size = static_cast<long long>(this->model->getDomain()->size());
        const auto& funcs = this->model->getTransitionFunctions();

        for (int s = 0; s < steps; ++s) {
            for (const auto& func : funcs) {
                // Apply transition function to all cells in parallel
#ifdef _OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (long long i = 0; i < domain_size; ++i) {
                    Coordinate<Dim> coord;
                    long long temp = i;
                    for (int d = Dim - 1; d >= 0; --d) {
                        coord[d] = temp % this->model->getDomain()->getExtent(d);
                        temp /= this->model->getDomain()->getExtent(d);
                    }

                    func(this->model, coord);
                }

                // After applying rule to all cells, swap buffers (this part is sequential)
                this->model->updateSubstates();
            }
        }
    }
};

/**
 * @brief OpenMP Active Cells Executor: Runs the simulation on active cells using OpenMP.
 */
template <std::size_t Dim>
class OmpActiveCellsExecutor : public Executor<Dim> {
public:
    explicit OmpActiveCellsExecutor(Model<Dim>* m) : Executor<Dim>(m) {}

    void run(int steps) override {
        if (!this->model || !this->model->getActiveCellsTracker()) return;

        auto tracker = this->model->getActiveCellsTracker();
        const auto& funcs = this->model->getTransitionFunctions();

        for (int s = 0; s < steps; ++s) {
            const auto& active_cells = tracker->getActiveCells();
            long long num_active = static_cast<long long>(active_cells.size());

            for (const auto& func : funcs) {
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic)
#endif
                for (long long i = 0; i < num_active; ++i) {
                    const auto& coord = active_cells[i];
                    func(this->model, coord);
                }
                this->model->updateSubstates();
            }
            tracker->update();
        }
    }
};

} // namespace OpenCAL

#endif // OPENCAL_CPP_EXECUTION_OMP_EXECUTOR_HPP
