#pragma once
// ============================================================================
//  interaction_registry.hpp — coupling dependency graph and pre-collision order
// ============================================================================
//
//  Each coupling declares the resources it reads and writes.  The graph links
//  writers to readers and produces a deterministic topological order, so the
//  execution sequence never depends on declaration order and a missing
//  producer fails during initialization instead of silently reading zeros.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace opencal
{

    struct SimulationAssembly;
    class ISweepHost;

    /// Per-block context handed to a coupling sweep factory during compilation.
    struct CouplingBuildContext
    {
        SimulationAssembly::BlockState &block;
        ISweepHost &sweep_host;
        BackendKind backend;
    };

    /// Descriptor for one coupling operator in the pre-collision dependency graph.
    /// Resource tags identify distribution fields and channels; an operator reads
    /// the values it consumes and writes every resource it produces or updates.
    struct CouplingOp
    {
        std::string name;
        std::vector<std::string> reads;
        std::vector<std::string> writes;
        std::function<void(CouplingBuildContext &)> build;
    };

    /// Dependency graph over coupling operators.  Construction and ordering are
    /// cold-path work performed once during compilation; the ordered result is
    /// reused for every block and every step.
    class CouplingGraph
    {
      public:
        void add(CouplingOp operation);
        /// Register a resource that exists before any coupling runs, such as a
        /// distribution field created by the state factory.
        void add_available_resource(std::string tag);

        /// Validate the graph and return its operators in execution order.
        /// Operators are grouped by dependency depth and sorted by name within a
        /// layer, which makes the order independent of insertion order.  Throws
        /// ConfigValidationFailed on duplicate writes, missing producers or cycles.
        std::vector<const CouplingOp *> topological_order() const;

        const std::vector<CouplingOp> &operations() const
        {
            return operations_;
        }

      private:
        std::vector<CouplingOp> operations_;
        std::vector<std::string> available_resources_;
    };

    namespace coupling_detail
    {

        template <typename Spec, typename Variant> struct VariantIndex;

        template <typename Spec, typename... Rest>
        struct VariantIndex<Spec, std::variant<Spec, Rest...>>
            : std::integral_constant<std::size_t, 0>
        {
        };

        template <typename Spec, typename First, typename... Rest>
        struct VariantIndex<Spec, std::variant<First, Rest...>>
            : std::integral_constant<std::size_t,
                                     1 + VariantIndex<Spec, std::variant<Rest...>>::value>
        {
        };

    } // namespace coupling_detail

    /// Registry that turns a typed coupling specification into its graph
    /// descriptor.  Adding a coupling only requires registering its descriptor;
    /// the scheduling and validation code never enumerates coupling kinds.
    class CouplingDescriptorRegistry
    {
      public:
        using Builder = std::function<CouplingOp(const CouplingSpec &, BackendKind)>;

        CouplingDescriptorRegistry() : builders_(std::variant_size_v<CouplingSpec>)
        {
        }

        template <typename Spec>
        void register_descriptor(std::function<CouplingOp(const Spec &, BackendKind)> builder)
        {
            constexpr std::size_t index = coupling_detail::VariantIndex<Spec, CouplingSpec>::value;
            builders_[index] =
                [builder = std::move(builder)](const CouplingSpec &spec, BackendKind backend)
            { return builder(std::get<Spec>(spec), backend); };
        }

        bool has_descriptor(const CouplingSpec &spec) const
        {
            const std::size_t index = spec.index();
            return index < builders_.size() && static_cast<bool>(builders_[index]);
        }

        CouplingOp create(const CouplingSpec &spec, BackendKind backend) const
        {
            const std::size_t index = spec.index();
            if (index >= builders_.size() || !builders_[index])
            {
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "no coupling descriptor registered for this specification");
                return {};
            }
            return builders_[index](spec, backend);
        }

      private:
        std::vector<Builder> builders_;
    };

    /// Registry containing the built-in coupling descriptors.  Callers may add
    /// descriptors to it during initialization before applying interactions.
    CouplingDescriptorRegistry &builtin_coupling_descriptors();

    /// Apply typed couplings.  `sweep_host` is the scheme's phase-sweep assembly
    /// surface; couplings register their sweeps through it.  `backend` selects the
    /// capability row so a coupling the device path cannot run fails during
    /// assembly instead of being silently ignored.
    void apply_interactions(SimulationAssembly &sim, ISweepHost &sweep_host,
                            const std::vector<CouplingSpec> &couplings,
                            BackendKind backend = BackendKind::CpuSerial);

} // namespace opencal
