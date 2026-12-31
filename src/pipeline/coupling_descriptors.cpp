#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/shan_chen_force_sweep.hpp>
#include <OpenCAL/interfaces/ISweepHost.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace opencal
{
    namespace
    {

        std::string distribution_tag(int index, std::string_view suffix)
        {
            return "distribution[" + std::to_string(index) + "]." + std::string(suffix);
        }

        std::string field_tag(int index, std::string_view field)
        {
            return distribution_tag(index, "field." + std::string(field));
        }

        std::string channel_tag(int index, std::string_view channel)
        {
            return distribution_tag(index, "channel." + std::string(channel));
        }

        /// Register a pre-collision sweep through the host, failing loudly on refusal.
        void add_pre_collision_sweep(ISweepHost &host, std::shared_ptr<core::ISweep> sweep,
                                     const std::string &label)
        {
            if (host.add_sweep(SweepPhase::PreCollision, std::move(sweep), label))
                return;
            OPENCAL_ERROR("Coupling: scheme rejected pre-collision sweep registration");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                          "scheme rejected pre-collision sweep registration");
        }

        void apply_pseudopotential(SimulationAssembly::BlockState &block, ISweepHost &sweep_host,
                                   const PseudopotentialCoupling &spec, BackendKind backend,
                                   const std::string &label)
        {
            using namespace dynamics::multiphase;

            const int target_index = spec.target;
            if (target_index < 0 || target_index >= static_cast<int>(block.distributions.size()))
            {
                OPENCAL_ERROR("Coupling: Pseudopotential target index out of bounds");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Target index out of bounds");
                return;
            }

            auto &distribution = block.distributions[target_index];
            dynamics::validate_coupling(distribution.representation,
                                        dynamics::CouplingKind::Pseudopotential, backend);
            if (!distribution.has_macro_fields)
                return;

            if (backend == BackendKind::Cuda)
            {
                if (!distribution.engine)
                    return;
                if (!distribution.force_view)
                {
                    OPENCAL_ERROR("Coupling: Pseudopotential target has no force field");
                    ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                                  "Pseudopotential target has no force field");
                    return;
                }
                auto *pdf_scheme =
                    dynamic_cast<opencal::scheme::IPdfScheme *>(distribution.engine.get());
                if (!pdf_scheme)
                {
                    OPENCAL_ERROR("Coupling: Pseudopotential target is not a PDF scheme");
                    ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                                  "Pseudopotential target is not a PDF scheme");
                    return;
                }
                // Bind ForceView so compile_pdf_gpu_setup mirrors d_force and
                // registers the two-pass GPU Shan-Chen PreCollision sweep.
                pdf_scheme->set_force_field(&distribution.force_view.value());
                return;
            }

            dispatch_by_lattice(
                distribution.lattice_tag,
                [&](auto lattice)
                {
                    using Lattice = typename decltype(lattice)::type;
                    if (!distribution.engine)
                        return;
                    if (!distribution.force_view)
                    {
                        OPENCAL_ERROR("Coupling: Pseudopotential target has no force field");
                        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                                      "Pseudopotential target has no force field");
                        return;
                    }

                    auto &pdfs = distribution.pdf_view<Lattice>();
                    auto *pdf_scheme =
                        dynamic_cast<opencal::scheme::IPdfScheme *>(distribution.engine.get());
                    if (!pdf_scheme)
                    {
                        OPENCAL_ERROR("Coupling: Pseudopotential target is not a PDF "
                                      "scheme");
                        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                                      "Pseudopotential target is not a PDF scheme");
                        return;
                    }
                    // The scheme reads ForceView during collision; the
                    // sweep below writes it in Phase A.
                    pdf_scheme->set_force_field(&distribution.force_view.value());

                    auto fluid = block.index_lists->fluid();
                    if (!fluid.empty())
                    {
                        auto sweep = std::make_shared<ShanChenForceSweep<Lattice, ShanChenEOS>>(
                            pdfs, *distribution.macro_view, *block.flag_field,
                            *distribution.force_view, ShanChenEOS(1.0),
                            static_cast<core::real_t>(spec.G),
                            static_cast<core::real_t>(spec.wall_psi),
                            static_cast<core::real_t>(spec.gravity), 1,
                            core::span<const core::Index>(fluid.data(), fluid.size()));
                        add_pre_collision_sweep(sweep_host, std::move(sweep), label);
                    }
                });
        }

        void apply_boussinesq(SimulationAssembly::BlockState &block, ISweepHost &sweep_host,
                              const BoussinesqCoupling &spec, BackendKind backend,
                              const std::string &label)
        {
            const int source_index = spec.source;
            const int target_index = spec.target;
            if (source_index < 0 || target_index < 0 ||
                source_index >= static_cast<int>(block.distributions.size()) ||
                target_index >= static_cast<int>(block.distributions.size()))
            {
                OPENCAL_ERROR("Coupling: Boussinesq source/target index out of bounds");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Source/target index out of bounds");
                return;
            }

            auto &source_distribution = block.distributions[source_index];
            auto &target_distribution = block.distributions[target_index];
            dynamics::validate_coupling(target_distribution.representation,
                                        dynamics::CouplingKind::Boussinesq, backend);

            auto temperature = source_distribution.scalar_views.find("temperature");
            if (temperature == source_distribution.scalar_views.end())
            {
                OPENCAL_ERROR("Coupling: Boussinesq source has no 'temperature' scalar field");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Source has no temperature scalar field");
                return;
            }
            if (!target_distribution.force_view)
            {
                OPENCAL_ERROR("Coupling: Boussinesq target has no force field");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Target has no force field");
                return;
            }

            auto fluid = block.index_lists->fluid();
            if (!fluid.empty())
            {
                auto force = std::make_shared<dynamics::thermal::BoussinesqForce>(
                    temperature->second, *target_distribution.force_view,
                    core::span<const core::Index>(fluid.data(), fluid.size()),
                    static_cast<core::real_t>(spec.g_beta), static_cast<core::real_t>(spec.T_ref),
                    spec.gravity_dir);
                add_pre_collision_sweep(sweep_host, std::move(force), label);
            }
        }

        void apply_phasefield(SimulationAssembly::BlockState &block, ISweepHost &sweep_host,
                              const PhaseFieldCoupling &spec, BackendKind backend,
                              const std::string &label)
        {
            const int source_index = spec.source;
            const int target_index = spec.target;
            if (source_index < 0 || target_index < 0 ||
                source_index >= static_cast<int>(block.distributions.size()) ||
                target_index >= static_cast<int>(block.distributions.size()))
            {
                OPENCAL_ERROR("Coupling: PhaseField source/target index out of bounds");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Source/target index out of bounds");
                return;
            }

            auto &source_distribution = block.distributions[source_index];
            auto &target_distribution = block.distributions[target_index];
            dynamics::validate_coupling(target_distribution.representation,
                                        dynamics::CouplingKind::PhaseField, backend);

            auto order_parameter = source_distribution.scalar_views.find("order_parameter");
            if (order_parameter == source_distribution.scalar_views.end())
            {
                OPENCAL_ERROR("Coupling: PhaseField source has no 'order_parameter' field");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Source has no order_parameter scalar field");
                return;
            }
            if (!source_distribution.force_view)
            {
                OPENCAL_ERROR("Coupling: PhaseField source has no force field");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Source has no force field");
                return;
            }
            if (!target_distribution.force_view)
            {
                OPENCAL_ERROR("Coupling: PhaseField target (fluid) has no force field");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Target has no force field");
                return;
            }
            if (!target_distribution.has_macro_fields)
            {
                OPENCAL_ERROR("Coupling: PhaseField target (fluid) has no macro fields");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Coupling",
                              "Target has no macro fields");
                return;
            }

            auto fluid = block.index_lists->fluid();
            if (!fluid.empty())
            {
                dispatch_by_lattice(
                    target_distribution.lattice_tag,
                    [&](auto lattice)
                    {
                        using Lattice = typename decltype(lattice)::type;

                        using ChemicalPotentialType =
                            dynamics::phase_field::ChemicalPotential<Lattice>;
                        ChemicalPotentialType chemical_potential(
                            static_cast<core::real_t>(spec.beta),
                            static_cast<core::real_t>(spec.kappa),
                            static_cast<core::real_t>(spec.phi_A),
                            static_cast<core::real_t>(spec.phi_B));

                        using PhaseFieldCouplingType =
                            dynamics::phase_field::PhaseFieldCoupling<Lattice>;
                        auto phase_field = std::make_shared<PhaseFieldCouplingType>(
                            order_parameter->second, *source_distribution.force_view,
                            *target_distribution.macro_view, *target_distribution.force_view,
                            core::span<const core::Index>(fluid.data(), fluid.size()),
                            chemical_potential, static_cast<core::real_t>(spec.rho_A),
                            static_cast<core::real_t>(spec.rho_B),
                            static_cast<core::real_t>(spec.phi_A),
                            static_cast<core::real_t>(spec.phi_B), spec.gravity,
                            static_cast<core::real_t>(spec.mobility), spec.consistent_flux,
                            spec.equation);

                        if (spec.consistent_flux)
                        {
                            auto &channels = target_distribution.channels;
                            auto &registry = block.channel_registry;
                            constexpr int dimension = Lattice::D;

                            const core::real_t *m_phi_c_components[3] = {};
                            for (int component = 0; component < dimension; ++component)
                                m_phi_c_components[component] =
                                    phase_field->m_phi_c_data(component);
                            const auto m_phi_c_handle =
                                registry.register_channel<dynamics::channel::MPhiC<dimension>>(
                                    "phase_field.fluid.m_phi_c");
                            channels.bind_vector_in(m_phi_c_handle, m_phi_c_components);

                            const core::real_t *grad_rho_components[3] = {};
                            for (int component = 0; component < dimension; ++component)
                                grad_rho_components[component] =
                                    phase_field->grad_rho_data(component);
                            const auto grad_rho_handle =
                                registry.register_channel<dynamics::channel::GradRho<dimension>>(
                                    "phase_field.fluid.grad_rho");
                            channels.bind_vector_in(grad_rho_handle, grad_rho_components);
                        }

                        if (spec.equation == "CahnHilliard")
                        {
                            auto &channels = source_distribution.channels;
                            auto &registry = block.channel_registry;
                            constexpr int dimension = Lattice::D;
                            const core::real_t *grad_mu_components[3] = {};
                            for (int component = 0; component < dimension; ++component)
                                grad_mu_components[component] =
                                    phase_field->grad_mu_data(component);
                            const auto grad_mu_handle =
                                registry.register_channel<dynamics::channel::GradMu<dimension>>(
                                    "phase_field.grad_mu");
                            channels.bind_vector_in(grad_mu_handle, grad_mu_components);
                        }

                        add_pre_collision_sweep(sweep_host, std::move(phase_field), label);
                    });
            }

            OPENCAL_INFO("Coupling: PhaseField registered (β=", spec.beta, ", κ=", spec.kappa,
                         ", ρ_A=", spec.rho_A, ", ρ_B=", spec.rho_B, ")");
        }

        CouplingOp make_pseudopotential_op(const PseudopotentialCoupling &spec,
                                           BackendKind /*backend*/)
        {
            CouplingOp operation;
            operation.name = "pseudopotential";
            operation.reads = {field_tag(spec.target, "rho"), "block.flags"};
            operation.writes = {field_tag(spec.target, "force")};
            operation.build = [spec](CouplingBuildContext &context)
            {
                apply_pseudopotential(context.block, context.sweep_host, spec, context.backend,
                                      "pseudopotential");
            };
            return operation;
        }

        CouplingOp make_boussinesq_op(const BoussinesqCoupling &spec, BackendKind /*backend*/)
        {
            CouplingOp operation;
            operation.name = "boussinesq";
            operation.reads = {field_tag(spec.source, "temperature"),
                               field_tag(spec.target, "force")};
            operation.writes = {field_tag(spec.target, "force")};
            operation.build = [spec](CouplingBuildContext &context)
            {
                apply_boussinesq(context.block, context.sweep_host, spec, context.backend,
                                 "boussinesq");
            };
            return operation;
        }

        CouplingOp make_phasefield_op(const PhaseFieldCoupling &spec, BackendKind /*backend*/)
        {
            CouplingOp operation;
            operation.name = "phase_field";
            operation.reads = {field_tag(spec.source, "order_parameter")};
            operation.writes = {field_tag(spec.source, "force"), field_tag(spec.target, "force"),
                                field_tag(spec.target, "rho")};
            if (spec.consistent_flux)
            {
                operation.writes.push_back(channel_tag(spec.target, "m_phi_c"));
                operation.writes.push_back(channel_tag(spec.target, "grad_rho"));
            }
            if (spec.equation == "CahnHilliard")
                operation.writes.push_back(channel_tag(spec.source, "grad_mu"));
            operation.build = [spec](CouplingBuildContext &context)
            {
                apply_phasefield(context.block, context.sweep_host, spec, context.backend,
                                 "phase_field");
            };
            return operation;
        }

    } // namespace

    CouplingDescriptorRegistry &builtin_coupling_descriptors()
    {
        static CouplingDescriptorRegistry registry;
        static const bool initialized = []()
        {
            registry.register_descriptor<PseudopotentialCoupling>(make_pseudopotential_op);
            registry.register_descriptor<BoussinesqCoupling>(make_boussinesq_op);
            registry.register_descriptor<PhaseFieldCoupling>(make_phasefield_op);
            return true;
        }();
        (void)initialized;
        return registry;
    }

} // namespace opencal
