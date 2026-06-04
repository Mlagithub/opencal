#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <iostream>
#include <filesystem>

namespace opencal::lbm::io {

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
 *   LBMConfig cfg;
 *   cfg.load(args.config_path());
 *   cfg.apply_overrides(args.overrides());   // --set key=value
 *   std::filesystem::create_directories(args.output_dir());
 * @endcode
 */
class CliArgs {
public:
    CliArgs(int argc, char* argv[]) {
        program_name_ = (argc > 0) ? argv[0] : "opencal";

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];

            if (arg == "--help" || arg == "-h") {
                help_ = true;
                return;
            } else if (arg == "--config" && i + 1 < argc) {
                config_path_ = argv[++i];
            } else if (arg == "--output-dir" && i + 1 < argc) {
                output_dir_ = argv[++i];
            } else if (arg == "--set" && i + 1 < argc) {
                std::string kv = argv[++i];
                auto eq = kv.find('=');
                if (eq == std::string::npos) {
                    throw std::runtime_error(
                        "--set expects key=value format, got: " + kv);
                }
                overrides_[kv.substr(0, eq)] = kv.substr(eq + 1);
            } else if (arg[0] != '\0') {
                positional_.push_back(arg);
            }
        }
    }

    /// Whether --help was requested.
    bool help() const { return help_; }

    /// Config file path (default: "config.yaml").
    const std::string& config_path() const { return config_path_; }

    /// Output directory (default: ".").
    const std::string& output_dir() const { return output_dir_; }

    /// Key-value overrides from --set flags.
    const std::unordered_map<std::string, std::string>& overrides() const {
        return overrides_;
    }

    /// Positional arguments (non-flag).
    const std::vector<std::string>& positional() const { return positional_; }

    /// Print usage to stdout.
    void print_help() const {
        std::cout
            << "Usage: " << program_name_ << " [options]\n\n"
            << "Options:\n"
            << "  --config <path>       Config file (default: config.yaml)\n"
            << "  --output-dir <path>   Output directory (default: .)\n"
            << "  --set <key=value>     Override a config value (repeatable)\n"
            << "                          e.g. --set Physics.Re=200\n"
            << "  --help, -h            Show this message\n"
            << "\nAll other parameters are read from the YAML config file.\n"
            << std::endl;
    }

private:
    std::string program_name_;
    std::string config_path_ = "config.yaml";
    std::string output_dir_ = ".";
    std::vector<std::string> positional_;
    std::unordered_map<std::string, std::string> overrides_;
    bool help_ = false;
};

} // namespace opencal::lbm::io
