#ifndef OPENCAL_CPP_EXECUTION_OMP_EXECUTOR_HPP
#define OPENCAL_CPP_EXECUTION_OMP_EXECUTOR_HPP

#include "executor.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace OpenCAL::Discrete {

template <std::size_t Dim>
class OmpExecutor : public Executor<Dim> {
public:
    explicit OmpExecutor(Model<Dim>* m) : Executor<Dim>(m) {}

    template <typename TransitionRule>
    void executeRule(TransitionRule& rule) {
        if (!this->model || !this->model->getDomain()) return;
        auto domain = this->model->getDomain();

        if constexpr (Dim == 1) {
            int R = domain->getHaloRadius();
            int W = domain->getExtent(0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int i = 0; i < W; ++i) {
                rule(this->model, static_cast<std::size_t>(i + R));
            }
        } else if constexpr (Dim == 2) {
            int R = domain->getHaloRadius();
            int W = domain->getExtent(1);
            int H = domain->getExtent(0);
            int memW = domain->getMemoryExtent(1);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    std::size_t idx = static_cast<std::size_t>((y + R) * memW + (x + R));
                    rule(this->model, idx);
                }
            }
        } else if constexpr (Dim == 3) {
            int R = domain->getHaloRadius();
            int W = domain->getExtent(2);
            int H = domain->getExtent(1);
            int D = domain->getExtent(0);
            int memW = domain->getMemoryExtent(2);
            int memH = domain->getMemoryExtent(1);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int z = 0; z < D; ++z) {
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        std::size_t idx = static_cast<std::size_t>(((z + R) * memH + (y + R)) * memW + (x + R));
                        rule(this->model, idx);
                    }
                }
            }
        }
    }
};

template <std::size_t Dim>
class OmpActiveCellsExecutor : public Executor<Dim> {
public:
    explicit OmpActiveCellsExecutor(Model<Dim>* m) : Executor<Dim>(m) {}

    template <typename TransitionRule>
    void executeRule(TransitionRule& rule) {
        if (!this->model || !this->model->getActiveCellsTracker()) return;

        auto tracker = this->model->getActiveCellsTracker();
        const auto& active_cells = tracker->getActiveCells();
        long long num_active = static_cast<long long>(active_cells.size());

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (long long i = 0; i < num_active; ++i) {
            rule(this->model, active_cells[i]);
        }
    }
};

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_EXECUTION_OMP_EXECUTOR_HPP
