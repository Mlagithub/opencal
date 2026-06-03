#pragma once

#include <paramweave/parameter.h>
#include <paramweave/parameter_template.h>
#include <OpenCAL/lbm/config/lbm_keys.hpp>
#include <OpenCAL/lbm/io/logger.hpp>
#include <string>

namespace opencal::lbm::io {

/**
 * @brief LBM configuration manager driven by the ParamWeave schema.
 * 
 * Provides type-safe access to simulation parameters defined in lbm_parameters.yaml.
 */
class LBMConfig {
public:
    LBMConfig() = default;

    /**
     * @brief Load configuration from a YAML or JSON file.
     * @param filepath Path to the configuration file
     */
    void load(const std::string& filepath) {
        try {
            param_.load(filepath);
            kp::io::message("Successfully loaded LBM configuration from: ", filepath);
        } catch(const std::exception& e) {
            kp::io::error("Failed to parse configuration file: ", filepath, " | ", e.what());
            throw std::runtime_error("Configuration load failed: " + std::string(e.what()));
        }
    }

    /**
     * @brief Get a value using the auto-generated Key types.
     * 
     * Example:
     *   auto re = config.get<opencal::lbm::config::PhysicsReKey>();
     */
    template <typename KeyType>
    typename KeyType::value_type get() const {
        return param_.get<KeyType>();
    }

    /**
     * @brief Get a value with a fallback if optional.
     */
    template <typename KeyType>
    typename KeyType::value_type get_or(typename KeyType::value_type fallback) const {
        return param_.get_or<KeyType>(fallback);
    }

private:
    paramweave::Parameter param_;
};

} // namespace opencal::lbm::io
