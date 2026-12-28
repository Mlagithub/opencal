#include <OpenCAL/physics/isothermal_flow.hpp>
#include <OpenCAL/physics/phasefield.hpp>
#include <OpenCAL/physics/pseudopotential.hpp>
#include <OpenCAL/physics/thermal_convection.hpp>

#include <gtest/gtest.h>

namespace opencal
{
    namespace
    {

        using core::lattice::D2Q9;

        TEST(ModelDefinitionTest, Isothermal)
        {
            IsothermalFlowModel<D2Q9> model;
            const auto definition = model.definition();

            EXPECT_EQ(definition.model_id, "IsothermalFlow");
            EXPECT_EQ(definition.blocks.size(), 1u);
            if (definition.blocks.size() == 1u)
            {
                EXPECT_EQ(definition.blocks[0].name, "fluid");
                EXPECT_EQ(definition.blocks[0].kind, BlockKind::Fluid);
                EXPECT_EQ(definition.blocks[0].has_macro, true);
                EXPECT_EQ(definition.blocks[0].has_force, false);
            }
        }

        TEST(ModelDefinitionTest, ThermalConvection)
        {
            ThermalConvectionModel<D2Q9, D2Q9> model;
            const auto definition = model.definition();

            EXPECT_EQ(definition.model_id, "ThermalConvection");
            EXPECT_EQ(definition.blocks.size(), 2u);
            if (definition.blocks.size() == 2u)
            {
                EXPECT_EQ(definition.blocks[0].kind, BlockKind::Fluid);
                EXPECT_EQ(definition.blocks[1].name, "temperature");
                EXPECT_EQ(definition.blocks[1].kind, BlockKind::Scalar);
                EXPECT_EQ(definition.blocks[1].scalar_fields.size(), 1u);
            }
        }

        TEST(ModelDefinitionTest, PhaseField)
        {
            PhaseFieldModel<D2Q9, D2Q9> model;
            const auto definition = model.definition();

            EXPECT_EQ(definition.model_id, "PhaseField");
            EXPECT_EQ(definition.blocks.size(), 2u);
            if (definition.blocks.size() == 2u)
            {
                EXPECT_EQ(definition.blocks[0].kind, BlockKind::Fluid);
                EXPECT_EQ(definition.blocks[1].name, "phase_field");
                EXPECT_EQ(definition.blocks[1].kind, BlockKind::Scalar);
                EXPECT_EQ(definition.blocks[1].has_force, true);
            }
        }

        TEST(ModelDefinitionTest, Pseudopotential)
        {
            PseudopotentialModel<D2Q9> model;
            const auto definition = model.definition();

            EXPECT_EQ(definition.model_id, "Pseudopotential");
            EXPECT_EQ(definition.blocks.size(), 1u);
            if (definition.blocks.size() == 1u)
            {
                EXPECT_EQ(definition.blocks[0].kind, BlockKind::Fluid);
                EXPECT_EQ(definition.blocks[0].has_force, true);
            }
        }

    } // namespace
} // namespace opencal
