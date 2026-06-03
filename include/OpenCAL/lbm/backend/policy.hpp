#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <span>

namespace opencal::lbm::backend {

/**
 * @brief Placeholder concept documentation for Execution Policies.
 * 
 * Any ExecutionPolicy must provide static methods:
 * 
 *   template <typename Callable>
 *   static void execute(std::span<const core::Index> indices, Callable&& func);
 * 
 *   template <typename Callable>
 *   static void execute_range(core::Index start, core::Index end, Callable&& func);
 */
struct ExecutionPolicy {};

} // namespace opencal::lbm::backend
