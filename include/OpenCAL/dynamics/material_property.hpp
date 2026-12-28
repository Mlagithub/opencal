#pragma once
// ============================================================================
//  material_property.hpp — field-dependent material property evaluators
// ============================================================================
//
//  A material property is either a constant or a function of the local
//  macroscopic state (density, velocity, temperature, velocity gradient).
//  Configurations resolve a cold-path IMaterialProperty into a plain
//  ResolvedMaterialProperty table entry indexed by material id.  The hot path
//  reads the POD entry and evaluates it inline, so it never allocates and never
//  performs a virtual call.

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>

#include <configweave/config.h>
#include <paramweave/parameter.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace opencal::dynamics
{

    /// Local macroscopic inputs available to a field-dependent property.
    struct MaterialLocalState
    {
        core::real_t rho = core::real_t(0);
        core::Vector<core::real_t, 3> velocity{};
        core::real_t temperature = core::real_t(0);
        /// Symmetric velocity gradient (strain rate) with the unused axes zero.
        core::Tensor2<3, core::real_t> velocity_gradient{};
    };

    enum class MaterialPropertyModel : std::uint8_t
    {
        None,
        Constant,
        Carreau,
    };

    struct CarreauParameters
    {
        core::real_t zero_shear_viscosity = core::real_t(0);
        core::real_t infinite_shear_viscosity = core::real_t(0);
        core::real_t relaxation_time = core::real_t(0);
        core::real_t exponent = core::real_t(1);
    };

    /// Plain resolved description of one material property.  It is trivially
    /// copyable and contains no owning storage, so the collision loops can read it
    /// without allocation or dispatch.
    struct ResolvedMaterialProperty
    {
        MaterialPropertyModel model = MaterialPropertyModel::None;
        core::real_t constant = core::real_t(0);
        CarreauParameters carreau{};

        bool has_value() const noexcept
        {
            return model != MaterialPropertyModel::None;
        }

        bool is_dynamic() const noexcept
        {
            return model != MaterialPropertyModel::None && model != MaterialPropertyModel::Constant;
        }

        static ResolvedMaterialProperty constant_viscosity(core::real_t viscosity) noexcept
        {
            ResolvedMaterialProperty property;
            property.model = MaterialPropertyModel::Constant;
            property.constant = viscosity;
            return property;
        }
    };

    /// Relaxation time corresponding to a kinematic viscosity.  The clamp matches
    /// the subgrid relaxation bound so an extreme property value cannot produce a
    /// non-positive or non-finite rate.
    inline core::real_t tau_from_viscosity(core::real_t viscosity) noexcept
    {
        core::real_t tau = core::real_t(3) * viscosity + core::real_t(0.5);
        if (tau < core::real_t(0.5001))
            tau = core::real_t(0.5001);
        if (tau > core::real_t(100))
            tau = core::real_t(100);
        return tau;
    }

    inline core::real_t omega_from_viscosity(core::real_t viscosity) noexcept
    {
        return core::real_t(1) / tau_from_viscosity(viscosity);
    }

    /// Magnitude sqrt(2 S:S) of the symmetric velocity gradient.
    inline core::real_t shear_rate_from_velocity_gradient(
        const core::Tensor2<3, core::real_t> &gradient) noexcept
    {
        const core::Tensor2<3, core::real_t> strain = gradient.sym();
        const core::real_t shear_sq = core::real_t(2) * strain.norm_sq();
        return std::sqrt(shear_sq);
    }

    /// Evaluate a resolved property at one node.  The switch is compiled inline
    /// and the built-in models touch only POD fields.
    inline core::real_t evaluate_material_property(const ResolvedMaterialProperty &property,
                                                   const MaterialLocalState &state) noexcept
    {
        switch (property.model)
        {
        case MaterialPropertyModel::None:
            return core::real_t(0);
        case MaterialPropertyModel::Constant:
            return property.constant;
        case MaterialPropertyModel::Carreau:
        {
            const core::real_t shear_rate =
                shear_rate_from_velocity_gradient(state.velocity_gradient);
            // The zero-shear branch returns the constant directly so the limit
            // gamma_dot -> 0 is bit-identical to a constant material.
            if (!(shear_rate > core::real_t(0)) ||
                !(property.carreau.relaxation_time > core::real_t(0)))
                return property.carreau.zero_shear_viscosity;

            const core::real_t lambda_shear = property.carreau.relaxation_time * shear_rate;
            const core::real_t factor = core::real_t(1) + lambda_shear * lambda_shear;
            const core::real_t exponent =
                (property.carreau.exponent - core::real_t(1)) / core::real_t(2);
            const core::real_t power = std::pow(factor, exponent);
            return property.carreau.infinite_shear_viscosity +
                   (property.carreau.zero_shear_viscosity -
                    property.carreau.infinite_shear_viscosity) *
                       power;
        }
        }
        return core::real_t(0);
    }

    /// Cold-path interface for a registered property evaluator.  Configurations
    /// create one through the registry and resolve it once into the material table.
    class IMaterialProperty
    {
      public:
        virtual ~IMaterialProperty() = default;

        virtual std::string_view type_name() const noexcept = 0;
        virtual core::real_t evaluate(const MaterialLocalState &state) const = 0;
        virtual ResolvedMaterialProperty resolve() const = 0;
    };

    class ConstantViscosityProperty final : public IMaterialProperty
    {
      public:
        explicit ConstantViscosityProperty(core::real_t viscosity) : viscosity_(viscosity)
        {
        }

        std::string_view type_name() const noexcept override
        {
            return "Constant";
        }

        core::real_t evaluate(const MaterialLocalState & /*state*/) const override
        {
            return viscosity_;
        }

        ResolvedMaterialProperty resolve() const override
        {
            return ResolvedMaterialProperty::constant_viscosity(viscosity_);
        }

      private:
        core::real_t viscosity_;
    };

    class CarreauViscosityProperty final : public IMaterialProperty
    {
      public:
        explicit CarreauViscosityProperty(const CarreauParameters &parameters)
            : parameters_(parameters)
        {
            validate();
        }

        explicit CarreauViscosityProperty(cfg::View config)
        {
            const auto zero_shear =
                paramweave::get_if_present<paramweave::MaterialsAnyViscosityModelMu0Key>(config);
            ASSERT_ENSURE(zero_shear.has_value(), ConfigValidationFailed,
                          "Materials.viscosity_model.mu0",
                          "Carreau viscosity model requires a numeric 'mu0'");
            const auto infinite_shear =
                paramweave::get_if_present<paramweave::MaterialsAnyViscosityModelMuInfKey>(config);
            ASSERT_ENSURE(infinite_shear.has_value(), ConfigValidationFailed,
                          "Materials.viscosity_model.mu_inf",
                          "Carreau viscosity model requires a numeric 'mu_inf'");
            const auto relaxation_time =
                paramweave::get_if_present<paramweave::MaterialsAnyViscosityModelLambdaKey>(config);
            ASSERT_ENSURE(relaxation_time.has_value(), ConfigValidationFailed,
                          "Materials.viscosity_model.lambda",
                          "Carreau viscosity model requires a numeric 'lambda'");
            const auto exponent =
                paramweave::get_if_present<paramweave::MaterialsAnyViscosityModelExponentKey>(
                    config);
            ASSERT_ENSURE(exponent.has_value(), ConfigValidationFailed,
                          "Materials.viscosity_model.exponent",
                          "Carreau viscosity model requires a numeric 'exponent'");

            parameters_.zero_shear_viscosity = static_cast<core::real_t>(*zero_shear);
            parameters_.infinite_shear_viscosity = static_cast<core::real_t>(*infinite_shear);
            parameters_.relaxation_time = static_cast<core::real_t>(*relaxation_time);
            parameters_.exponent = static_cast<core::real_t>(*exponent);
            validate();
        }

        std::string_view type_name() const noexcept override
        {
            return "Carreau";
        }

        core::real_t evaluate(const MaterialLocalState &state) const override
        {
            return evaluate_material_property(resolve(), state);
        }

        ResolvedMaterialProperty resolve() const override
        {
            ResolvedMaterialProperty property;
            property.model = MaterialPropertyModel::Carreau;
            property.carreau = parameters_;
            return property;
        }

      private:
        void validate() const
        {
            ASSERT_ENSURE(std::isfinite(parameters_.zero_shear_viscosity) &&
                              parameters_.zero_shear_viscosity > core::real_t(0),
                          ConfigValidationFailed, "Materials.viscosity_model.mu0",
                          "Carreau mu0 must be finite and positive");
            ASSERT_ENSURE(std::isfinite(parameters_.infinite_shear_viscosity) &&
                              parameters_.infinite_shear_viscosity >= core::real_t(0),
                          ConfigValidationFailed, "Materials.viscosity_model.mu_inf",
                          "Carreau mu_inf must be finite and non-negative");
            ASSERT_ENSURE(std::isfinite(parameters_.relaxation_time) &&
                              parameters_.relaxation_time >= core::real_t(0),
                          ConfigValidationFailed, "Materials.viscosity_model.lambda",
                          "Carreau lambda must be finite and non-negative");
            ASSERT_ENSURE(std::isfinite(parameters_.exponent) &&
                              parameters_.exponent > core::real_t(0),
                          ConfigValidationFailed, "Materials.viscosity_model.exponent",
                          "Carreau exponent must be finite and positive");
        }

        CarreauParameters parameters_;
    };

    using MaterialPropertyRegistry =
        core::Registry<std::string, std::unique_ptr<IMaterialProperty>, cfg::View>;

    inline MaterialPropertyRegistry &material_property_registry()
    {
        static MaterialPropertyRegistry registry;
        static const bool initialized = [](MaterialPropertyRegistry &target)
        {
            target.regist("Carreau", [](cfg::View config)
                          { return std::make_unique<CarreauViscosityProperty>(config); });
            target.regist("Constant",
                          [](cfg::View config)
                          {
                              const auto viscosity = paramweave::get_if_present<
                                  paramweave::MaterialsAnyViscosityModelViscosityKey>(config);
                              ASSERT_ENSURE(viscosity.has_value() && std::isfinite(*viscosity) &&
                                                *viscosity > 0.0,
                                            ConfigValidationFailed,
                                            "Materials.viscosity_model.viscosity",
                                            "Constant viscosity model requires a "
                                            "finite positive 'viscosity'");
                              return std::make_unique<ConstantViscosityProperty>(
                                  static_cast<core::real_t>(*viscosity));
                          });
            return true;
        }(registry);
        (void)initialized;
        return registry;
    }

    /// Per-material resolved property table.  Lookup by material id is a bounded
    /// vector index; out-of-range ids fall back to the no-override entry.
    class MaterialPropertyTable
    {
      public:
        void resize(std::size_t material_count)
        {
            viscosity_.assign(material_count, ResolvedMaterialProperty{});
        }

        void set_viscosity(std::size_t material_id, const ResolvedMaterialProperty &property)
        {
            if (material_id >= viscosity_.size())
                viscosity_.resize(material_id + 1);
            viscosity_[material_id] = property;
        }

        void finalize()
        {
            has_override_ = false;
            has_dynamic_ = false;
            uniform_constant_ = true;
            uniform_viscosity_ = core::real_t(0);
            bool have_constant = false;

            for (const ResolvedMaterialProperty &entry : viscosity_)
            {
                if (!entry.has_value())
                {
                    uniform_constant_ = false;
                    continue;
                }
                has_override_ = true;
                if (entry.is_dynamic())
                {
                    has_dynamic_ = true;
                    uniform_constant_ = false;
                    continue;
                }
                if (!have_constant)
                {
                    uniform_viscosity_ = entry.constant;
                    have_constant = true;
                }
                else if (entry.constant != uniform_viscosity_)
                {
                    uniform_constant_ = false;
                }
            }
            uniform_constant_ = uniform_constant_ && have_constant && !has_dynamic_;
        }

        const ResolvedMaterialProperty &viscosity(std::int16_t material_id) const noexcept
        {
            if (material_id < 0 || static_cast<std::size_t>(material_id) >= viscosity_.size())
                return empty_;
            return viscosity_[static_cast<std::size_t>(material_id)];
        }

        bool has_viscosity_override() const noexcept
        {
            return has_override_;
        }

        bool has_dynamic_viscosity() const noexcept
        {
            return has_dynamic_;
        }

        bool has_override_for(core::span<const std::int16_t> material_ids) const noexcept
        {
            if (!has_override_)
                return false;
            for (std::int16_t material_id : material_ids)
            {
                if (viscosity(material_id).has_value())
                    return true;
            }
            return false;
        }

        bool has_dynamic_for(core::span<const std::int16_t> material_ids) const noexcept
        {
            if (!has_dynamic_)
                return false;
            for (std::int16_t material_id : material_ids)
            {
                if (viscosity(material_id).is_dynamic())
                    return true;
            }
            return false;
        }

        bool uniform_constant_for(core::span<const std::int16_t> material_ids,
                                  core::real_t &value) const noexcept
        {
            if (!has_override_ || material_ids.empty())
                return false;
            bool have_value = false;
            core::real_t candidate = core::real_t(0);
            for (std::int16_t material_id : material_ids)
            {
                const ResolvedMaterialProperty &entry = viscosity(material_id);
                if (entry.model != MaterialPropertyModel::Constant)
                    return false;
                if (!have_value)
                {
                    candidate = entry.constant;
                    have_value = true;
                }
                else if (entry.constant != candidate)
                {
                    return false;
                }
            }
            if (!have_value)
                return false;
            value = candidate;
            return true;
        }

      private:
        std::vector<ResolvedMaterialProperty> viscosity_;
        ResolvedMaterialProperty empty_{};
        bool has_override_ = false;
        bool has_dynamic_ = false;
        bool uniform_constant_ = false;
        core::real_t uniform_viscosity_ = core::real_t(0);
    };

    static_assert(std::is_trivially_copyable_v<ResolvedMaterialProperty>,
                  "resolved material properties must be plain values for the "
                  "collision hot path");

} // namespace opencal::dynamics
