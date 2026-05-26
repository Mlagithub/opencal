#ifndef OPENCAL_CPP_EXECUTION_EXECUTOR_HPP
#define OPENCAL_CPP_EXECUTION_EXECUTOR_HPP

#include "../core/model.hpp"

namespace OpenCAL {

/**
 * @brief Base class for execution engines.
 *        Executors define HOW the simulation steps through time (Serial, OMP, MPI).
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
class Executor {
protected:
    Model<Dim>* model;

public:
    explicit Executor(Model<Dim>* m) : model(m) {}
    virtual ~Executor() = default;

    /**
     * @brief Run the simulation for a given number of steps.
     * 
     * @param steps Number of simulation steps to execute.
     */
    virtual void run(int steps) = 0;
};

/**
 * @brief Serial Executor: Runs the simulation sequentially over the entire domain.
 */
template <std::size_t Dim>
class SerialExecutor : public Executor<Dim> {
public:
    explicit SerialExecutor(Model<Dim>* m) : Executor<Dim>(m) {}

    void run(int steps) override {
        if (!this->model || !this->model->getDomain()) return;

        auto domain_size = this->model->getDomain()->size();
        const auto& funcs = this->model->getTransitionFunctions();

        for (int s = 0; s < steps; ++s) {
            for (const auto& func : funcs) {
                for (std::size_t i = 0; i < domain_size; ++i) {
                    // For a fully generic engine, we need to map flat index back to coordinate
                    // We will implement an inverse map or iterative coordinate generator in domain later,
                    // but for now, since we need Coordinate, let's assume 2D and 3D flat to coord mapping.
                    
                    // Note: To make it generic across Dim, we can compute the coordinate from flat index here.
                    Coordinate<Dim> coord;
                    std::size_t temp = i;
                    for (int d = Dim - 1; d >= 0; --d) {
                        coord[d] = temp % this->model->getDomain()->getExtent(d);
                        temp /= this->model->getDomain()->getExtent(d);
                    }

                    func(this->model, coord);
                }
                // After applying each rule to all cells, swap buffers
                this->model->updateSubstates();
            }
        }
    }
};

/**
 * @brief Serial Active Cells Executor: Runs the simulation sequentially ONLY on active cells.
 */
template <std::size_t Dim>
class SerialActiveCellsExecutor : public Executor<Dim> {
public:
    explicit SerialActiveCellsExecutor(Model<Dim>* m) : Executor<Dim>(m) {}

    void run(int steps) override {
        if (!this->model || !this->model->getActiveCellsTracker()) return;

        auto tracker = this->model->getActiveCellsTracker();
        const auto& funcs = this->model->getTransitionFunctions();

        for (int s = 0; s < steps; ++s) {
            const auto& active_cells = tracker->getActiveCells();
            
            for (const auto& func : funcs) {
                for (const auto& coord : active_cells) {
                    func(this->model, coord);
                }
                this->model->updateSubstates();
            }
            tracker->update();
        }
    }
};

} // namespace OpenCAL

#endif // OPENCAL_CPP_EXECUTION_EXECUTOR_HPP
