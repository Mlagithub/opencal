#include <OpenCAL/observers/observer_output.hpp>

namespace opencal::observers {

ObserverOutput::ObserverOutput(const std::string& output_dir)
    : output_dir_(output_dir)
{
    std::filesystem::create_directories(output_dir_);
}

void ObserverOutput::register_csv(const std::string& name,
                  const std::vector<std::string>& columns)
{
    channels_[name] = {name, "csv", columns};
    // Create CSV file with header
    std::string fname = output_dir_ + "/" + name + ".csv";
    std::ofstream out(fname);
    if (out.is_open()) {
        out << "Step";
        for (auto& c : columns) out << "," << c;
        out << "\n";
    }
}

void ObserverOutput::register_vti(const std::string& name) {
    channels_[name] = {name, "vti", {}};
}

void ObserverOutput::write_csv_row(const std::string& channel,
                   core::Index step,
                   const std::vector<core::real_t>& values)
{
    std::string fname = output_dir_ + "/" + channel + ".csv";
    std::ofstream out(fname, std::ios::app);
    if (!out.is_open()) return;
    out << step;
    for (auto v : values) out << "," << v;
    out << "\n";
}

bool ObserverOutput::write_vti_snapshot(const std::string& channel,
                        const domain::MacroView& macro,
                        core::Index step,
                        double dx, double dy, double dz,
                        const std::vector<domain::AnyFieldView>& fields)
{
    std::ostringstream fname;
    fname << output_dir_ << "/" << channel << "_step_"
          << std::setw(8) << std::setfill('0') << step << ".vti";

    io::VtkXmlWriter vti(fname.str(), macro, dx, dy, dz);
    for (const auto& field : fields) {
        vti.add_field(field);
    }
    vti.set_field_data("Step", step);
    return vti.write();
}

bool ObserverOutput::write_vti_snapshot(const std::string& channel,
                        const domain::MacroView& macro,
                        core::Index step,
                        const domain::ScalarView* temperature)
{
    std::vector<domain::AnyFieldView> fields;
    fields.push_back(domain::AnyFieldView(macro));
    if (temperature) {
        fields.push_back(domain::AnyFieldView(*temperature));
    }
    return write_vti_snapshot(channel, macro, step,
                              1.0, 1.0, 1.0, fields);
}

void ObserverOutput::write_manifest(core::Index Nx, core::Index Ny, core::Index Nz,
                    double Re, double tau)
{
    std::string fname = output_dir_ + "/metadata.yaml";
    std::ofstream out(fname);
    if (!out.is_open()) return;

    out << "# OpenCAL Observer Output Manifest\n"
        << "output_dir: \"" << output_dir_ << "\"\n"
        << "grid: [" << Nx << ", " << Ny << ", " << Nz << "]\n"
        << "Re: " << Re << "\n"
        << "tau: " << tau << "\n"
        << "channels:\n";
    for (auto& [name, ch] : channels_) {
        out << "  - name: \"" << name << "\"\n"
            << "    format: \"" << ch.ext << "\"\n";
        if (!ch.columns.empty()) {
            out << "    columns: [";
            for (size_t i = 0; i < ch.columns.size(); ++i) {
                if (i > 0) out << ", ";
                out << "\"" << ch.columns[i] << "\"";
            }
            out << "]\n";
        }
    }
}

} // namespace opencal::observers
