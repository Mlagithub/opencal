#include <OpenCAL/io/cli_args.hpp>

namespace opencal::io
{

    CliArgs::CliArgs(int argc, char *argv[])
    {
        program_name_ = (argc > 0) ? argv[0] : "opencal";

        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];

            if (arg == "--help" || arg == "-h")
            {
                help_ = true;
                return;
            }
            else if (arg == "--config" && i + 1 < argc)
            {
                config_path_ = argv[++i];
            }
            else if (arg == "--output-dir" && i + 1 < argc)
            {
                output_dir_ = argv[++i];
            }
            else if (arg == "--set" && i + 1 < argc)
            {
                std::string kv = argv[++i];
                auto eq = kv.find('=');
                ASSERT_ARG_VALID(eq != std::string::npos, "--set",
                                 "Expects key=value format, got: " + kv);
                overrides_[kv.substr(0, eq)] = kv.substr(eq + 1);
            }
            else if (arg[0] != '\0')
            {
                positional_.push_back(arg);
            }
        }
    }

    void CliArgs::print_help() const
    {
        std::cout << "Usage: " << program_name_ << " [options]\n\n"
                  << "Options:\n"
                  << "  --config <path>       Config file (default: config.yaml)\n"
                  << "  --output-dir <path>   Output directory (default: .)\n"
                  << "  --set <key=value>     Override a config value (repeatable)\n"
                  << "                          e.g. --set Physics.Re=200\n"
                  << "  --help, -h            Show this message\n"
                  << "\nAll other parameters are read from the YAML config file.\n"
                  << std::endl;
    }

} // namespace opencal::io
