#pragma once

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>

#include <memory>
#include <string>

namespace opencal::initialization
{

using InitialConditionRegistry =
    core::Registry<std::string, std::unique_ptr<IInitialCondition>>;

/// Link anchor for the built-in registrations in initialization.cpp.
InitialConditionRegistry &initial_condition_registry();

} // namespace opencal::initialization

#define OPENCAL_REGISTER_INITIAL_CONDITION(Impl, RegName, suffix)               \
    static const opencal::core::Registrar<                                      \
        opencal::initialization::InitialConditionRegistry, Impl>                \
        _reg_ic_##suffix{                                                       \
            opencal::initialization::InitialConditionRegistry::instance(),      \
            RegName }
