#ifndef OPENCAL_CPP_CORE_MODEL_HPP
#define OPENCAL_CPP_CORE_MODEL_HPP

#include "domain.hpp"
#include "neighborhood.hpp"
#include "substate.hpp"
#include "../../discrete/optimization/active_cells.hpp"
#include <memory>
#include <vector>
#include <stdexcept>

namespace OpenCAL::Discrete {

/**
 * @brief Represents the Cellular Automaton model, aggregating Domain, Neighborhood, and Substates.
 *        Note: Transition rules and execution strategies are handled by Executors, not the Model.
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
class Model {
private:
    std::unique_ptr<Domain<Dim>> domain;
    Neighborhood<Dim> neighborhood;
    BoundaryCondition boundary_condition;
    
    // Optional tracker for optimizations (can be null if not used)
    std::unique_ptr<ActiveCellsTracker<Dim>> active_cells_tracker;
    
    // Abstract base class for substates held by the model so we can call update() generically
    class SubstateBase {
    public:
        virtual ~SubstateBase() = default;
        virtual void update() = 0;
        virtual void syncBoundaries(BoundaryCondition bc) = 0;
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
        void syncBoundaries(BoundaryCondition bc) override {
            substate->syncBoundaries(bc);
        }
    };

    std::vector<std::unique_ptr<SubstateBase>> substates;

public:
    Model(std::unique_ptr<Domain<Dim>> d,
          const Neighborhood<Dim>& neigh,
          BoundaryCondition bc = BoundaryCondition::Flat)
        : domain(std::move(d)), neighborhood(neigh), boundary_condition(bc) {
        neighborhood.precomputeMemoryOffsets(domain.get());
    }

    /**
     * @brief Adds a substate to the model's pipeline.
     */
    template <typename T>
    void addSubstate(std::shared_ptr<Substate<T, Dim>> substate) {
        substates.push_back(std::make_unique<SubstateWrapper<T>>(substate));
    }

    const Domain<Dim>* getDomain() const { return domain.get(); }
    const Neighborhood<Dim>& getNeighborhood() const { return neighborhood; }
    BoundaryCondition getBoundaryCondition() const { return boundary_condition; }

    /**
     * @brief Injects an active cells tracker into the model.
     *        This allows executors to manage optimizations without coupling the Model to OpenMP.
     */
    void setActiveCellsTracker(std::unique_ptr<ActiveCellsTracker<Dim>> tracker) {
        active_cells_tracker = std::move(tracker);
    }

    ActiveCellsTracker<Dim>* getActiveCellsTracker() { return active_cells_tracker.get(); }

    /**
     * @brief Updates all registered substates (swaps buffers).
     */
    void updateSubstates() {
        for (auto& s : substates) {
            s->update();
        }
    }

    /**
     * @brief Synchronizes the halo regions (Ghost Cells) for all substates according to the boundary condition.
     */
    void syncBoundaries() {
        for (auto& s : substates) {
            s->syncBoundaries(boundary_condition);
        }
    }
};

using Model1D = Model<1>;
using Model2D = Model<2>;
using Model3D = Model<3>;

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_CORE_MODEL_HPP
