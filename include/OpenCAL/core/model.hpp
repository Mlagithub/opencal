#ifndef OPENCAL_CPP_CORE_MODEL_HPP
#define OPENCAL_CPP_CORE_MODEL_HPP

#include "domain.hpp"
#include "neighborhood.hpp"
#include "substate.hpp"
#include "../optimization/active_cells.hpp"
#include <memory>
#include <vector>
#include <stdexcept>
#include <functional>

namespace OpenCAL {

/**
 * @brief Represents the Cellular Automaton model, aggregating Domain, Neighborhood, Substates, and Rules.
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
class Model {
private:
    std::unique_ptr<Domain<Dim>> domain;
    Neighborhood<Dim> neighborhood;
    std::unique_ptr<ActiveCellsTracker<Dim>> active_cells_tracker;
    BoundaryCondition boundary_condition;
    OptimizationStrategy optimization_strategy;
    
    // Abstract base class for substates held by the model so we can call update() generically
    class SubstateBase {
    public:
        virtual ~SubstateBase() = default;
        virtual void update() = 0;
    };

    template <typename T>
    class SubstateWrapper : public SubstateBase {
    private:
        std::shared_ptr<Substate<T, Dim>> substate;
    public:
        explicit SubstateWrapper(std::shared_ptr<Substate<T, Dim>> s) : substate(s) {}
        void update() override {
            substate->update();
        }
    };

    std::vector<std::unique_ptr<SubstateBase>> substates;
    std::vector<std::function<void(Model<Dim>*, const Coordinate<Dim>&)>> transition_functions;

public:
    Model(std::unique_ptr<Domain<Dim>> d,
          const Neighborhood<Dim>& neigh,
          BoundaryCondition bc = BoundaryCondition::Flat,
          OptimizationStrategy opt = OptimizationStrategy::None)
        : domain(std::move(d)), neighborhood(neigh), boundary_condition(bc), optimization_strategy(opt) {
        
        switch (optimization_strategy) {
            case OptimizationStrategy::ActiveCellsNaive:
                active_cells_tracker = std::make_unique<ActiveCellsNaive<Dim>>(domain.get());
                break;
            case OptimizationStrategy::ActiveCellsOmp:
#ifdef _OPENMP
                active_cells_tracker = std::make_unique<ActiveCellsOmp<Dim>>(domain.get());
#else
                throw std::runtime_error("OpenMP is not enabled but OptimizationStrategy::ActiveCellsOmp was requested");
#endif
                break;
            case OptimizationStrategy::None:
            case OptimizationStrategy::ActiveCellsCLL:
            default:
                active_cells_tracker = nullptr;
                break;
        }
    }

    /**
     * @brief Adds a substate to the model's pipeline.
     */
    template <typename T>
    void addSubstate(std::shared_ptr<Substate<T, Dim>> substate) {
        substates.push_back(std::make_unique<SubstateWrapper<T>>(substate));
    }

    /**
     * @brief Adds a transition function (rule) to the model.
     */
    void addTransitionFunction(std::function<void(Model<Dim>*, const Coordinate<Dim>&)> func) {
        transition_functions.push_back(std::move(func));
    }

    const Domain<Dim>* getDomain() const { return domain.get(); }
    const Neighborhood<Dim>& getNeighborhood() const { return neighborhood; }
    BoundaryCondition getBoundaryCondition() const { return boundary_condition; }
    ActiveCellsTracker<Dim>* getActiveCellsTracker() { return active_cells_tracker.get(); }

    /**
     * @brief Updates all registered substates (swaps buffers).
     */
    void updateSubstates() {
        for (auto& s : substates) {
            s->update();
        }
    }

    const std::vector<std::function<void(Model<Dim>*, const Coordinate<Dim>&)>>& getTransitionFunctions() const {
        return transition_functions;
    }
};

using Model1D = Model<1>;
using Model2D = Model<2>;
using Model3D = Model<3>;

} // namespace OpenCAL

#endif // OPENCAL_CPP_CORE_MODEL_HPP
