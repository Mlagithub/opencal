#include <OpenCAL/pipeline/interaction_registry.hpp>

#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace opencal
{
    namespace
    {

        void fail_coupling(const std::string &message)
        {
            OPENCAL_ERROR("Coupling: ", message);
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling", message);
        }

    } // namespace

    void CouplingGraph::add(CouplingOp operation)
    {
        operations_.push_back(std::move(operation));
    }

    void CouplingGraph::add_available_resource(std::string tag)
    {
        available_resources_.push_back(std::move(tag));
    }

    std::vector<const CouplingOp *> CouplingGraph::topological_order() const
    {
        const std::size_t count = operations_.size();

        std::unordered_map<std::string, std::size_t> operator_by_name;
        for (std::size_t index = 0; index < count; ++index)
        {
            const std::string &name = operations_[index].name;
            if (name.empty())
            {
                fail_coupling("coupling operator has an empty name");
                return {};
            }
            if (!operator_by_name.emplace(name, index).second)
            {
                fail_coupling("duplicate coupling operator name '" + name + "'");
                return {};
            }
        }

        // Track every writer per resource so duplicate writes and missing
        // producers are both reported before any sweep is constructed.
        std::unordered_map<std::string, std::vector<std::size_t>> writers;
        for (std::size_t index = 0; index < count; ++index)
        {
            const CouplingOp &operation = operations_[index];
            for (const std::string &tag : operation.writes)
            {
                if (tag.empty())
                {
                    fail_coupling("coupling operator '" + operation.name +
                                  "' declares an empty write resource");
                    return {};
                }
                std::vector<std::size_t> &tag_writers = writers[tag];
                if (std::find(tag_writers.begin(), tag_writers.end(), index) == tag_writers.end())
                    tag_writers.push_back(index);
            }
        }

        // Several operators may touch one resource only as an ordered chain:
        // one writer may assign it, and every later writer must read the value
        // first (read-modify-write).  Two independent writers would race on the
        // same field and are rejected as a configuration error.
        for (const auto &entry : writers)
        {
            const std::string &tag = entry.first;
            const std::vector<std::size_t> &tag_writers = entry.second;
            if (tag_writers.size() < 2)
                continue;
            std::vector<std::size_t> assign_writers;
            for (std::size_t writer : tag_writers)
            {
                const auto &reads = operations_[writer].reads;
                if (std::find(reads.begin(), reads.end(), tag) == reads.end())
                    assign_writers.push_back(writer);
            }
            if (assign_writers.size() > 1)
            {
                fail_coupling("duplicate write to resource '" + tag + "' by coupling operators '" +
                              operations_[assign_writers[0]].name + "' and '" +
                              operations_[assign_writers[1]].name + "'");
                return {};
            }
        }

        const std::unordered_set<std::string> available(available_resources_.begin(),
                                                        available_resources_.end());
        for (std::size_t index = 0; index < count; ++index)
        {
            const CouplingOp &operation = operations_[index];
            for (const std::string &tag : operation.reads)
            {
                if (tag.empty())
                {
                    fail_coupling("coupling operator '" + operation.name +
                                  "' declares an empty read resource");
                    return {};
                }
                bool produced = available.count(tag) > 0;
                if (!produced)
                {
                    const auto found = writers.find(tag);
                    if (found != writers.end())
                    {
                        for (std::size_t writer : found->second)
                        {
                            if (writer != index)
                            {
                                produced = true;
                                break;
                            }
                        }
                    }
                }
                if (!produced)
                {
                    fail_coupling("coupling operator '" + operation.name + "' reads resource '" +
                                  tag + "' with no producer");
                    return {};
                }
            }
        }

        // A writer precedes every other operator that reads its resource.
        std::vector<std::unordered_set<std::size_t>> edges(count);
        std::vector<std::size_t> indegree(count, 0);
        for (std::size_t reader = 0; reader < count; ++reader)
        {
            for (const std::string &tag : operations_[reader].reads)
            {
                const auto found = writers.find(tag);
                if (found == writers.end())
                    continue;
                for (std::size_t writer : found->second)
                {
                    if (writer == reader)
                        continue;
                    if (edges[writer].insert(reader).second)
                        ++indegree[reader];
                }
            }
        }

        // Longest-path depth assigns each operator to a layer.  Sorting by
        // (layer, name) keeps same-layer operators alphabetical and makes the
        // result independent of the order descriptors were registered in.
        std::vector<std::size_t> depth(count, 0);
        std::queue<std::size_t> ready;
        for (std::size_t index = 0; index < count; ++index)
        {
            if (indegree[index] == 0)
                ready.push(index);
        }

        std::size_t processed = 0;
        while (!ready.empty())
        {
            const std::size_t current = ready.front();
            ready.pop();
            ++processed;
            for (std::size_t next : edges[current])
            {
                depth[next] = std::max(depth[next], depth[current] + 1);
                if (--indegree[next] == 0)
                    ready.push(next);
            }
        }

        if (processed != count)
        {
            std::vector<std::string> cycle_names;
            for (std::size_t index = 0; index < count; ++index)
            {
                if (indegree[index] > 0)
                    cycle_names.push_back(operations_[index].name);
            }
            std::sort(cycle_names.begin(), cycle_names.end());
            std::string joined;
            for (const std::string &name : cycle_names)
            {
                if (!joined.empty())
                    joined += ", ";
                joined += name;
            }
            fail_coupling("coupling dependency cycle detected among: " + joined);
            return {};
        }

        std::vector<std::size_t> ordered(count);
        std::iota(ordered.begin(), ordered.end(), 0);
        std::sort(ordered.begin(), ordered.end(),
                  [&](std::size_t left, std::size_t right)
                  {
                      if (depth[left] != depth[right])
                          return depth[left] < depth[right];
                      return operations_[left].name < operations_[right].name;
                  });

        std::vector<const CouplingOp *> result;
        result.reserve(count);
        for (std::size_t index : ordered)
            result.push_back(&operations_[index]);
        return result;
    }

    void apply_interactions(SimulationAssembly &sim, ISweepHost &sweep_host,
                            const std::vector<CouplingSpec> &couplings, BackendKind backend)
    {
        if (couplings.empty())
            return;

        CouplingGraph graph;
        // Resources created by the state factory exist before any coupling runs,
        // so reading them does not require an upstream coupling producer.
        for (const auto &block : sim.blocks)
        {
            if (block.flag_field)
                graph.add_available_resource("block.flags");
            for (std::size_t index = 0; index < block.distributions.size(); ++index)
            {
                const auto &distribution = block.distributions[index];
                const std::string prefix = "distribution[" + std::to_string(index) + "].field.";
                if (distribution.has_macro_fields)
                    graph.add_available_resource(prefix + "rho");
                if (distribution.force_view.has_value())
                    graph.add_available_resource(prefix + "force");
                for (const auto &entry : distribution.scalar_views)
                    graph.add_available_resource(prefix + entry.first);
            }
        }

        const CouplingDescriptorRegistry &descriptors = builtin_coupling_descriptors();
        for (const CouplingSpec &coupling : couplings)
            graph.add(descriptors.create(coupling, backend));

        // Build and order the graph once per compilation, then replay the same
        // sequence for every block.
        const std::vector<const CouplingOp *> ordered = graph.topological_order();
        for (auto &block : sim.blocks)
        {
            for (const CouplingOp *operation : ordered)
            {
                CouplingBuildContext context{block, sweep_host, backend};
                if (operation->build)
                    operation->build(context);
            }
        }
    }

} // namespace opencal
