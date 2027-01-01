// ============================================================================
//  test_coupling_dag.cpp — coupling operator graph ordering and validation
// ============================================================================

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/interfaces/ISweepHost.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace opencal
{
    namespace
    {

        std::string invalid_message(const std::function<void()> &action)
        {
            try
            {
                action();
            }
            catch (const ConfigValidationFailed &error)
            {
                return error.what();
            }
            return {};
        }

        class ActionSweep final : public core::ISweep
        {
          public:
            explicit ActionSweep(std::function<void()> action) : action_(std::move(action))
            {
            }

            void execute(const core::StepContext & /*context*/) override
            {
                action_();
            }

          private:
            std::function<void()> action_;
        };

        class CollectingSweepHost final : public ISweepHost
        {
          public:
            bool add_sweep(SweepPhase phase, std::shared_ptr<core::ISweep> sweep,
                           std::string label = {}) override
            {
                if (phase != SweepPhase::PreCollision || !sweep)
                    return false;
                sweeps.push_back(std::move(sweep));
                labels.push_back(std::move(label));
                return true;
            }

            std::vector<std::shared_ptr<core::ISweep>> sweeps;
            std::vector<std::string> labels;
        };

        CouplingOp make_transform_op(const std::string &name, std::vector<std::string> reads,
                                     std::vector<std::string> writes, std::function<void()> action)
        {
            CouplingOp operation;
            operation.name = name;
            operation.reads = std::move(reads);
            operation.writes = std::move(writes);
            operation.build = [action = std::move(action)](CouplingBuildContext &context)
            {
                context.sweep_host.add_sweep(SweepPhase::PreCollision,
                                             std::make_shared<ActionSweep>(action), "");
            };
            return operation;
        }

        TEST(CouplingGraph, BuiltinDescriptorsDeclareResources)
        {
            CouplingDescriptorRegistry &registry = builtin_coupling_descriptors();

            const CouplingOp boussinesq =
                registry.create(BoussinesqCoupling{1, 0, 0.02, 0.5, 1}, BackendKind::CpuSerial);
            EXPECT_EQ(boussinesq.name, "boussinesq");
            EXPECT_NE(std::find(boussinesq.reads.begin(), boussinesq.reads.end(),
                                "distribution[1].field.temperature"),
                      boussinesq.reads.end());
            EXPECT_NE(std::find(boussinesq.writes.begin(), boussinesq.writes.end(),
                                "distribution[0].field.force"),
                      boussinesq.writes.end());

            PhaseFieldCoupling phase_field_spec;
            phase_field_spec.source = 1;
            phase_field_spec.target = 0;
            phase_field_spec.consistent_flux = true;
            phase_field_spec.equation = "CahnHilliard";
            const CouplingOp phase_field =
                registry.create(phase_field_spec, BackendKind::CpuSerial);
            EXPECT_EQ(phase_field.name, "phase_field");
            EXPECT_NE(std::find(phase_field.reads.begin(), phase_field.reads.end(),
                                "distribution[1].field.order_parameter"),
                      phase_field.reads.end());
            EXPECT_NE(std::find(phase_field.writes.begin(), phase_field.writes.end(),
                                "distribution[0].field.rho"),
                      phase_field.writes.end());
            EXPECT_NE(std::find(phase_field.writes.begin(), phase_field.writes.end(),
                                "distribution[0].channel.m_phi_c"),
                      phase_field.writes.end());
            EXPECT_NE(std::find(phase_field.writes.begin(), phase_field.writes.end(),
                                "distribution[1].channel.grad_mu"),
                      phase_field.writes.end());

            const CouplingOp pseudopotential = registry.create(
                PseudopotentialCoupling{0, -5.0, -5e-6, 1.0}, BackendKind::CpuSerial);
            EXPECT_EQ(pseudopotential.name, "pseudopotential");
            EXPECT_NE(std::find(pseudopotential.reads.begin(), pseudopotential.reads.end(),
                                "distribution[0].field.rho"),
                      pseudopotential.reads.end());
            EXPECT_NE(std::find(pseudopotential.writes.begin(), pseudopotential.writes.end(),
                                "distribution[0].field.force"),
                      pseudopotential.writes.end());
        }

        TEST(CouplingGraph, OrdersPhaseFieldThermalAndFlowBeforeConsumers)
        {
            CouplingDescriptorRegistry &registry = builtin_coupling_descriptors();

            PhaseFieldCoupling phase_field_spec;
            phase_field_spec.source = 1;
            phase_field_spec.target = 0;
            BoussinesqCoupling thermal_spec{2, 0, 0.02, 0.5, 1};

            CouplingOp flow;
            flow.name = "flow";
            flow.reads = {"distribution[0].field.rho", "distribution[0].field.force"};
            flow.writes = {"distribution[0].field.velocity"};

            CouplingGraph graph;
            graph.add_available_resource("distribution[0].field.force");
            graph.add_available_resource("distribution[1].field.order_parameter");
            graph.add_available_resource("distribution[2].field.temperature");

            // Register consumers before producers to prove order comes from
            // dependencies rather than declaration order.  The thermal
            // coupling reads and updates the force written by the phase-field
            // coupling, so it must run after it and before the flow consumer.
            graph.add(std::move(flow));
            graph.add(registry.create(thermal_spec, BackendKind::CpuSerial));
            graph.add(registry.create(phase_field_spec, BackendKind::CpuSerial));

            const std::vector<const CouplingOp *> ordered = graph.topological_order();
            ASSERT_EQ(ordered.size(), 3u);
            EXPECT_EQ(ordered[0]->name, "phase_field");
            EXPECT_EQ(ordered[1]->name, "boussinesq");
            EXPECT_EQ(ordered[2]->name, "flow");
        }

        TEST(CouplingGraph, OrdersSameLayerAlphabeticallyAndDeterministically)
        {
            std::vector<std::pair<std::string, std::vector<std::string>>> names{
                {"alpha", {}}, {"zeta", {}}, {"beta", {"alpha"}}, {"gamma", {"zeta"}}};

            std::vector<std::string> reference_order;
            std::vector<std::string> reference_layers{"alpha", "zeta", "beta", "gamma"};

            for (int rotation = 0; rotation < 4; ++rotation)
            {
                CouplingGraph graph;
                for (int offset = 0; offset < 4; ++offset)
                {
                    const auto &entry = names[(offset + rotation) % 4];
                    std::vector<std::string> writes;
                    writes.push_back(entry.first);
                    graph.add(
                        make_transform_op(entry.first, entry.second, std::move(writes), [] {}));
                }
                const std::vector<const CouplingOp *> ordered = graph.topological_order();
                std::vector<std::string> actual;
                for (const CouplingOp *operation : ordered)
                    actual.push_back(operation->name);
                EXPECT_EQ(actual, reference_layers);
                if (reference_order.empty())
                    reference_order = actual;
                else
                    EXPECT_EQ(actual, reference_order);
            }
        }

        TEST(CouplingGraph, RejectsDependencyCycle)
        {
            CouplingGraph graph;
            graph.add(make_transform_op("first", {"resource_y"}, {"resource_x"}, [] {}));
            graph.add(make_transform_op("second", {"resource_x"}, {"resource_y"}, [] {}));

            const std::string message = invalid_message([&] { graph.topological_order(); });
            EXPECT_NE(message.find("cycle"), std::string::npos) << message;
            EXPECT_NE(message.find("first"), std::string::npos) << message;
            EXPECT_NE(message.find("second"), std::string::npos) << message;
        }

        TEST(CouplingGraph, RejectsDuplicateWrites)
        {
            CouplingGraph graph;
            graph.add(make_transform_op("first", {}, {"shared"}, [] {}));
            graph.add(make_transform_op("second", {}, {"shared"}, [] {}));

            const std::string message = invalid_message([&] { graph.topological_order(); });
            EXPECT_NE(message.find("duplicate write"), std::string::npos) << message;
            EXPECT_NE(message.find("shared"), std::string::npos) << message;
            EXPECT_NE(message.find("first"), std::string::npos) << message;
            EXPECT_NE(message.find("second"), std::string::npos) << message;
        }

        TEST(CouplingGraph, RejectsMissingProducer)
        {
            CouplingGraph graph;
            graph.add(make_transform_op("consumer", {"missing_field"}, {"output"}, [] {}));

            const std::string message = invalid_message([&] { graph.topological_order(); });
            EXPECT_NE(message.find("consumer"), std::string::npos) << message;
            EXPECT_NE(message.find("missing_field"), std::string::npos) << message;
            EXPECT_NE(message.find("producer"), std::string::npos) << message;
        }

        TEST(CouplingGraph, SwappedRegistrationOrderProducesBitwiseIdenticalResult)
        {
            constexpr std::size_t nodes = 16;
            std::vector<core::real_t> phi(nodes);
            for (std::size_t index = 0; index < nodes; ++index)
                phi[index] =
                    static_cast<core::real_t>(index) * core::real_t(0.25) - core::real_t(1.5);

            std::vector<std::vector<core::real_t>> results;
            std::vector<std::vector<std::string>> executed_orders;

            for (int pass = 0; pass < 2; ++pass)
            {
                std::vector<core::real_t> rho(nodes, core::real_t(0));
                std::vector<core::real_t> force(nodes, core::real_t(0));
                std::vector<core::real_t> velocity(nodes, core::real_t(0));

                CouplingOp phase_field =
                    make_transform_op("phase_field", {"field.phi"}, {"field.rho"},
                                      [&rho, &phi, nodes]
                                      {
                                          for (std::size_t index = 0; index < nodes; ++index)
                                              rho[index] =
                                                  phi[index] * core::real_t(2) + core::real_t(1);
                                      });
                CouplingOp thermal =
                    make_transform_op("thermal_convection", {"field.rho"}, {"field.force"},
                                      [&force, &rho, nodes]
                                      {
                                          for (std::size_t index = 0; index < nodes; ++index)
                                              force[index] = rho[index] + core::real_t(3.5);
                                      });
                CouplingOp flow =
                    make_transform_op("flow", {"field.force"}, {"field.velocity"},
                                      [&velocity, &force, nodes]
                                      {
                                          for (std::size_t index = 0; index < nodes; ++index)
                                              velocity[index] = force[index] * force[index];
                                      });

                CouplingGraph graph;
                graph.add_available_resource("field.phi");
                if (pass == 0)
                {
                    graph.add(std::move(phase_field));
                    graph.add(std::move(thermal));
                    graph.add(std::move(flow));
                }
                else
                {
                    graph.add(std::move(flow));
                    graph.add(std::move(thermal));
                    graph.add(std::move(phase_field));
                }

                const std::vector<const CouplingOp *> ordered = graph.topological_order();
                SimulationAssembly::BlockState block;
                CollectingSweepHost host;
                for (const CouplingOp *operation : ordered)
                {
                    CouplingBuildContext context{block, host, BackendKind::CpuSerial};
                    operation->build(context);
                }

                std::vector<std::string> order;
                for (const CouplingOp *operation : ordered)
                    order.push_back(operation->name);
                executed_orders.push_back(std::move(order));

                for (const auto &sweep : host.sweeps)
                    sweep->execute(core::StepContext{0, 0});
                results.push_back(std::move(velocity));
            }

            ASSERT_EQ(executed_orders.size(), 2u);
            const std::vector<std::string> expected{"phase_field", "thermal_convection", "flow"};
            EXPECT_EQ(executed_orders[0], expected);
            EXPECT_EQ(executed_orders[1], expected);
            ASSERT_EQ(results[0].size(), results[1].size());
            EXPECT_EQ(std::memcmp(results[0].data(), results[1].data(),
                                  results[0].size() * sizeof(core::real_t)),
                      0);
        }

        TEST(CouplingGraph, RealPhaseFieldAndThermalSweepsKeepOrderAcrossRegistrationSwaps)
        {
            constexpr core::Index nx = 4;
            constexpr core::Index ny = 4;
            constexpr core::Index nz = 1;
            const core::Index nodes = nx * ny * nz;

            std::vector<std::string> reference_labels;
            std::vector<core::real_t> reference_force;
            std::vector<core::real_t> reference_density;

            for (int pass = 0; pass < 2; ++pass)
            {
                SimulationAssembly assembly;
                assembly.blocks.emplace_back();
                auto &block = assembly.blocks.back();
                block.nx = nx;
                block.ny = ny;
                block.nz = nz;
                block.per_x = false;
                block.per_y = false;
                block.per_z = false;

                block.distributions.reserve(3);
                auto &fluid = block.add_fluid_distribution("fluid", LatticeTag::D2Q9, true, true);
                auto &phase_field = block.add_scalar_distribution("phase_field", LatticeTag::D2Q5,
                                                                  {"order_parameter"}, true, false);
                auto &temperature = block.add_scalar_distribution("temperature", LatticeTag::D2Q5,
                                                                  {"temperature"}, false, false);

                auto &order_parameter = phase_field.scalar_views.at("order_parameter");
                auto &thermal_value = temperature.scalar_views.at("temperature");
                for (core::Index index = 0; index < nodes; ++index)
                {
                    const core::real_t x = static_cast<core::real_t>(index % nx);
                    const core::real_t y = static_cast<core::real_t>(index / nx);
                    order_parameter(index) = (x - core::real_t(1.5)) / core::real_t(2);
                    thermal_value(index) = core::real_t(0.5) + core::real_t(0.1) * y;
                }

                auto index_lists = std::make_shared<domain::IndexLists>();
                for (core::Index index = 0; index < nodes; ++index)
                    index_lists->add_node(index, NodeFlag::FLUID);
                block.index_lists = index_lists;

                PhaseFieldCoupling phase_field_spec;
                phase_field_spec.source = 1;
                phase_field_spec.target = 0;
                BoussinesqCoupling thermal_spec{2, 0, 0.02, 0.5, 1};
                std::vector<CouplingSpec> specs;
                if (pass == 0)
                {
                    specs.push_back(phase_field_spec);
                    specs.push_back(thermal_spec);
                }
                else
                {
                    specs.push_back(thermal_spec);
                    specs.push_back(phase_field_spec);
                }

                CollectingSweepHost host;
                apply_interactions(assembly, host, specs, BackendKind::CpuSerial);
                const std::vector<std::string> expected_labels{"phase_field", "boussinesq"};
                EXPECT_EQ(host.labels, expected_labels);

                for (const auto &sweep : host.sweeps)
                    sweep->execute(core::StepContext{0, 0});

                std::vector<core::real_t> force_values;
                std::vector<core::real_t> density_values;
                force_values.reserve(nodes * 3);
                density_values.reserve(nodes);
                ASSERT_TRUE(fluid.force_view.has_value());
                ASSERT_TRUE(fluid.macro_view.has_value());
                for (core::Index index = 0; index < nodes; ++index)
                {
                    const auto force = fluid.force_view->force(index);
                    force_values.push_back(force[0]);
                    force_values.push_back(force[1]);
                    force_values.push_back(force[2]);
                    density_values.push_back(fluid.macro_view->rho(index));
                }

                if (pass == 0)
                {
                    reference_labels = host.labels;
                    reference_force = std::move(force_values);
                    reference_density = std::move(density_values);
                }
                else
                {
                    EXPECT_EQ(host.labels, reference_labels);
                    ASSERT_EQ(force_values.size(), reference_force.size());
                    ASSERT_EQ(density_values.size(), reference_density.size());
                    EXPECT_EQ(std::memcmp(force_values.data(), reference_force.data(),
                                          reference_force.size() * sizeof(core::real_t)),
                              0);
                    EXPECT_EQ(std::memcmp(density_values.data(), reference_density.data(),
                                          reference_density.size() * sizeof(core::real_t)),
                              0);
                }
            }
        }

    } // namespace
} // namespace opencal
