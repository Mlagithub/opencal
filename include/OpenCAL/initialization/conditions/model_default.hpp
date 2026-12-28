#pragma once

#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/initialization/initial_condition_registry.hpp>

namespace opencal::initialization
{

    /// Default condition: keep whatever the model wrote in initialize_fields().
    class ModelDefault final : public IInitialCondition
    {
      public:
        std::string_view name() const override
        {
            return "ModelDefault";
        }
        void apply(const InitContext &, InitialFieldSet &) const override
        {
        }
    };

} // namespace opencal::initialization

OPENCAL_REGISTER_INITIAL_CONDITION(opencal::initialization::ModelDefault, "ModelDefault",
                                   ic_model_default);
