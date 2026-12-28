// ============================================================================
//  register_balancers.cpp — built-in load balancer registration anchor
// ============================================================================
//
//  Greedy, Morton and Metis are registered here through core::Registrar from
//  core/registry.hpp.  A static library only pulls object files whose symbols
//  are referenced, so the compile root calls the anchor below; that reference
//  keeps this translation unit (and the three strategy implementation units
//  named by the registrars) in the link closure of every executable.

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/decomposition/greedy_balancer.hpp>
#include <OpenCAL/decomposition/load_balancer.hpp>
#include <OpenCAL/decomposition/metis_balancer.hpp>
#include <OpenCAL/decomposition/morton_balancer.hpp>

namespace opencal::decomposition
{

    namespace
    {
        const core::Registrar<LoadBalancerRegistry, GreedyBalancer> _reg_greedy{
            LoadBalancerRegistry::instance(), "Greedy"};
        const core::Registrar<LoadBalancerRegistry, MortonBalancer> _reg_morton{
            LoadBalancerRegistry::instance(), "Morton"};
        const core::Registrar<LoadBalancerRegistry, MetisBalancer> _reg_metis{
            LoadBalancerRegistry::instance(), "Metis"};
    } // namespace

    void ensure_builtin_balancers_linked()
    {
    }

} // namespace opencal::decomposition
