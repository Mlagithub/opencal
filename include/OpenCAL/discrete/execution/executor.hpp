#ifndef OPENCAL_CPP_EXECUTION_EXECUTOR_HPP
#define OPENCAL_CPP_EXECUTION_EXECUTOR_HPP

#include "../../discrete/core/model.hpp"

namespace OpenCAL::Discrete {

template <std::size_t Dim>
class Executor {
protected:
    Model<Dim>* model;

public:
    explicit Executor(Model<Dim>* m) : model(m) {}
    virtual ~Executor() = default;
    
    Model<Dim>* getModel() const { return model; }
};

template <std::size_t Dim>
class SerialExecutor : public Executor<Dim> {
public:
    explicit SerialExecutor(Model<Dim>* m) : Executor<Dim>(m) {}

    template <typename TransitionRule>
    void executeRule(TransitionRule& rule) {
        if (!this->model || !this->model->getDomain()) return;
        auto domain = this->model->getDomain();

        if constexpr (Dim == 1) {
            int R = domain->getHaloRadius();
            int W = domain->getExtent(0);
            for (int i = 0; i < W; ++i) {
                rule(this->model, static_cast<std::size_t>(i + R));
            }
        } else if constexpr (Dim == 2) {
            int R = domain->getHaloRadius();
            int W = domain->getExtent(1);
            int H = domain->getExtent(0);
            int memW = domain->getMemoryExtent(1);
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
class SerialActiveCellsExecutor : public Executor<Dim> {
public:
    explicit SerialActiveCellsExecutor(Model<Dim>* m) : Executor<Dim>(m) {}

    template <typename TransitionRule>
    void executeRule(TransitionRule& rule) {
        if (!this->model || !this->model->getActiveCellsTracker()) return;

        auto tracker = this->model->getActiveCellsTracker();
        const auto& active_cells = tracker->getActiveCells();
        
        for (std::size_t idx : active_cells) {
            rule(this->model, idx);
        }
    }
};

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_EXECUTION_EXECUTOR_HPP
