#pragma once

#include <OpenCAL/core/assert_policy.hpp>

#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace opencal::io
{

    /**
     * @brief Minimal command-line argument parser for LBM solvers.
     *
     * Supported flags:
     *   --config <path>      Config file path (default: "config.yaml")
     *   --output-dir <path>  Output directory for VTK, CSV, logs (default: ".")
     *   --set <key=value>    Override a config value (repeatable)
     *   --help               Print usage and exit
     *
     * All substantive parameters go in the YAML config file.
     * --set enables parameter sweeps and quick overrides without editing YAML.
     *
     * Usage:
     * @code
     *   CliArgs args(argc, argv);
     *   paramweave::Parameter params;
     *   params.load(args.config_path(), args.overrides());
     *   std::filesystem::create_directories(args.output_dir());
     * @endcode
     */
    class CliArgs
    {
      public:
        CliArgs(int argc, char *argv[]);

        /// Whether --help was requested.
        bool help() const
        {
            return help_;
        }

        /// Config file path (default: "config.yaml").
        const std::string &config_path() const
        {
            return config_path_;
        }

        /// Output directory (default: ".").
        const std::string &output_dir() const
        {
            return output_dir_;
        }

        /// Key-value overrides from --set flags.
        const std::unordered_map<std::string, std::string> &overrides() const
        {
            return overrides_;
        }

        /// Positional arguments (non-flag).
        const std::vector<std::string> &positional() const
        {
            return positional_;
        }

        /// Print usage to stdout.
        void print_help() const;

      private:
        std::string program_name_;
        std::string config_path_ = "config.yaml";
        std::string output_dir_ = ".";
        std::vector<std::string> positional_;
        std::unordered_map<std::string, std::string> overrides_;
        bool help_ = false;
    };

} // namespace opencal::io
