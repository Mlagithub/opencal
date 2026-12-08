#pragma once

#include <OpenCAL/initialization/initial_condition.hpp>

namespace opencal::initialization
{

/// Default condition: keep whatever the model wrote in initialize_fields().
class ModelDefault final : public IInitialCondition
{
public:
    std::string_view name() const override { return "ModelDefault"; }
    void apply(const InitContext &, InitialFieldSet &) const override {}
};

} // namespace opencal::initialization
