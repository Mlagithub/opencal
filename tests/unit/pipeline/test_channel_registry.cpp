// ============================================================================
//  test_channel_registry.cpp — dynamic slot allocation and conflict checks
// ============================================================================

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <gtest/gtest.h>

#include <functional>
#include <set>
#include <string>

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

        TEST(ChannelRegistry, DuplicateTagRegistrationNamesBothChannels)
        {
            dynamics::ChannelRegistry registry;
            registry.register_channel<dynamics::channel::LambdaN<2>>("phase_field.lambda_n");

            const std::string message = invalid_message(
                [&]
                { registry.register_channel<dynamics::channel::LambdaN<2>>("thermal.lambda_n"); });

            EXPECT_NE(message.find("phase_field.lambda_n"), std::string::npos);
            EXPECT_NE(message.find("thermal.lambda_n"), std::string::npos);
            EXPECT_NE(message.find("LambdaN"), std::string::npos);
        }

        TEST(ChannelRegistry, DuplicateNameRegistrationNamesBothTypes)
        {
            dynamics::ChannelRegistry registry;
            registry.register_channel<dynamics::channel::MPhiC<2>>("shared.channel");

            const std::string message = invalid_message(
                [&]
                { registry.register_channel<dynamics::channel::GradRho<2>>("shared.channel"); });

            EXPECT_NE(message.find("shared.channel"), std::string::npos);
            EXPECT_NE(message.find("MPhiC"), std::string::npos);
            EXPECT_NE(message.find("GradRho"), std::string::npos);
        }

        TEST(ChannelStorage, DuplicateSlotBindingThrowsWithName)
        {
            dynamics::ChannelRegistry registry;
            const auto handle = registry.register_channel<dynamics::channel::OrderParameter>(
                "phase_field.order_parameter");

            core::real_t first[4] = {};
            core::real_t second[4] = {};
            dynamics::ChannelStorage storage;
            storage.bind_out(handle, first);

            const std::string message = invalid_message([&] { storage.bind_out(handle, second); });

            EXPECT_NE(message.find("phase_field.order_parameter"), std::string::npos);
            EXPECT_NE(message.find("slot"), std::string::npos);
        }

        TEST(ChannelRegistry, RejectsRegistrationPastScalarLimit)
        {
            dynamics::ChannelRegistry registry;
            registry.register_instance("wide.channel", dynamics::channel::ChannelKind::ScalarIn,
                                       31);

            const std::string message = invalid_message(
                [&]
                {
                    registry.register_instance("overflow.channel",
                                               dynamics::channel::ChannelKind::ScalarIn, 2);
                });

            EXPECT_NE(message.find("overflow.channel"), std::string::npos);
            EXPECT_NE(message.find("32"), std::string::npos);
        }

        TEST(ChannelRegistry, PhaseFieldAndThermalConvectionShareOneRegistry)
        {
            dynamics::ChannelRegistry registry;

            const auto order_parameter =
                registry.register_channel<dynamics::channel::OrderParameter>(
                    "phase_field.order_parameter");
            const auto lambda_n =
                registry.register_channel<dynamics::channel::LambdaN<2>>("phase_field.lambda_n");
            const auto grad_mu =
                registry.register_channel<dynamics::channel::GradMu<2>>("phase_field.grad_mu");
            const auto advection = registry.register_channel<dynamics::channel::AdvectionVelocity>(
                "phase_field.advection_velocity");
            const auto m_phi_c =
                registry.register_channel<dynamics::channel::MPhiC<2>>("phase_field.fluid.m_phi_c");
            const auto grad_rho = registry.register_channel<dynamics::channel::GradRho<2>>(
                "phase_field.fluid.grad_rho");
            const auto temperature = registry.register_instance(
                "thermal.temperature", dynamics::channel::ChannelKind::ScalarIn, 1);

            // Channels with the same compile-time slot in the old layout must now
            // receive distinct handles so neither coupling overwrites the other.
            EXPECT_NE(lambda_n.slot, m_phi_c.slot);
            EXPECT_NE(grad_mu.slot, grad_rho.slot);

            const auto handle_table = registry.handle_table();
            EXPECT_EQ(handle_table.tag_slots[dynamics::channel::ChannelTraits<
                          dynamics::channel::OrderParameter>::tag_index],
                      order_parameter.slot);
            EXPECT_EQ(handle_table.tag_slots[dynamics::channel::ChannelTraits<
                          dynamics::channel::LambdaN<2>>::tag_index],
                      lambda_n.slot);
            EXPECT_EQ(handle_table.tag_slots[dynamics::channel::ChannelTraits<
                          dynamics::channel::MPhiC<2>>::tag_index],
                      m_phi_c.slot);

            std::set<int> input_slots;
            std::set<int> output_slots;
            std::set<int> macro_slots;
            for (const auto &entry : registry.runtime_table())
            {
                std::set<int> *slots = &input_slots;
                if (entry.kind == dynamics::channel::ChannelKind::ScalarOut)
                    slots = &output_slots;
                else if (entry.kind == dynamics::channel::ChannelKind::Macro)
                    slots = &macro_slots;
                EXPECT_TRUE(slots->insert(entry.slot).second)
                    << "duplicate slot " << entry.slot << " for " << entry.name;
            }

            const core::Index nodes = 4;
            domain::FieldStorage phi_storage(nodes, 1);
            domain::FieldStorage lambda_storage(nodes, 2);
            domain::FieldStorage grad_mu_storage(nodes, 2);
            domain::FieldStorage m_phi_c_storage(nodes, 2);
            domain::FieldStorage grad_rho_storage(nodes, 2);
            domain::FieldStorage temperature_storage(nodes, 1);
            domain::FieldStorage macro_storage(nodes, 4);

            representation::pdf::ScalarView phi_view(phi_storage, 2, 2, 1);
            representation::pdf::MacroView macro_view(macro_storage, 2, 2, 1);

            const core::real_t *lambda_components[2] = {lambda_storage.component(0),
                                                        lambda_storage.component(1)};
            const core::real_t *grad_mu_components[2] = {grad_mu_storage.component(0),
                                                         grad_mu_storage.component(1)};
            const core::real_t *m_phi_c_components[2] = {m_phi_c_storage.component(0),
                                                         m_phi_c_storage.component(1)};
            const core::real_t *grad_rho_components[2] = {grad_rho_storage.component(0),
                                                          grad_rho_storage.component(1)};

            dynamics::ChannelStorage scalar_channels;
            scalar_channels.bind_out(order_parameter, phi_view.data());
            scalar_channels.bind_vector_in(lambda_n, lambda_components);
            scalar_channels.bind_vector_in(grad_mu, grad_mu_components);
            scalar_channels.bind_macro(advection, &macro_view);

            dynamics::ChannelStorage fluid_channels;
            fluid_channels.bind_vector_in(m_phi_c, m_phi_c_components);
            fluid_channels.bind_vector_in(grad_rho, grad_rho_components);

            dynamics::ChannelStorage thermal_channels;
            thermal_channels.bind_in(temperature, temperature_storage.component(0));

            for (core::Index idx = 0; idx < nodes; ++idx)
            {
                const core::real_t value = static_cast<core::real_t>(idx);
                lambda_storage.component(0)[idx] = core::real_t(10) + value;
                lambda_storage.component(1)[idx] = core::real_t(11) + value;
                grad_mu_storage.component(0)[idx] = core::real_t(20) + value;
                m_phi_c_storage.component(0)[idx] = core::real_t(30) + value;
                grad_rho_storage.component(1)[idx] = core::real_t(40) + value;
                temperature_storage.component(0)[idx] = core::real_t(50) + value;
                macro_view.ux(idx) = core::real_t(0.5);
            }

            for (core::Index idx = 0; idx < nodes; ++idx)
            {
                const core::real_t value = static_cast<core::real_t>(idx);
                EXPECT_DOUBLE_EQ(scalar_channels.in_ptr<dynamics::channel::LambdaN<2>>(0)[idx],
                                 core::real_t(10) + value);
                EXPECT_DOUBLE_EQ(scalar_channels.in_ptr<dynamics::channel::LambdaN<2>>(1)[idx],
                                 core::real_t(11) + value);
                EXPECT_DOUBLE_EQ(scalar_channels.in_ptr<dynamics::channel::GradMu<2>>(0)[idx],
                                 core::real_t(20) + value);
                EXPECT_DOUBLE_EQ(fluid_channels.in_ptr<dynamics::channel::MPhiC<2>>(0)[idx],
                                 core::real_t(30) + value);
                EXPECT_DOUBLE_EQ(fluid_channels.in_ptr<dynamics::channel::GradRho<2>>(1)[idx],
                                 core::real_t(40) + value);
                EXPECT_EQ(thermal_channels.in_ptr<dynamics::channel::LambdaN<2>>(0), nullptr);
                EXPECT_DOUBLE_EQ(scalar_channels.macro_ux_ptr(advection.slot)[idx],
                                 core::real_t(0.5));
                EXPECT_EQ(thermal_channels.macro_ux_ptr(advection.slot), nullptr);
            }
        }

    } // namespace
} // namespace opencal
