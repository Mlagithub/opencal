#include <OpenCAL/OpenCAL.hpp>

#include <filesystem>

int main(int argc, char *argv[])
{
    using namespace opencal;

    // RAII: initialises MPI (if available), finalises on scope exit
    communication::MpiEnvironment mpi_env;

    io::CliArgs args(argc, argv);
    if (args.help())
    {
        args.print_help();
        return 0;
    }

    try
    {
        paramweave::Parameter params;
        params.load(args.config_path(), args.overrides());

        // Derive case name from config filename (strip .yaml and directory prefix)
        std::string config_path = args.config_path();
        std::filesystem::path p(config_path);
        std::string case_name = p.stem().string();

        auto sim = Simulation::init(params.view(), case_name, args.output_dir());
        return exit_code(sim.run());
    }
    catch (const std::exception &e)
    {
        OPENCAL_ERROR(e.what());
        return exit_code(classify_exception(e));
    }
}
