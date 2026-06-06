#include <OpenCAL/io/config.hpp>

namespace opencal::io {

std::vector<LBMConfig::ValidationMessage> LBMConfig::validate() const {
    std::vector<ValidationMessage> msgs;
    try {
        double tau = 1.0 / get<paramweave::PhysicsNuKey>();
        if (tau <= 0.5) msgs.push_back({ValidationMessage::FATAL, "tau <= 0.5: relaxation time too small for positive viscosity"});
    } catch (...) {}
    try {
        double u_lbm = get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        if (u_lbm >= 0.577) msgs.push_back({ValidationMessage::FATAL, "u_lbm >= c_s: Mach number too high"});
    } catch (...) {}
    return msgs;
}

std::string LBMConfig::dump_schema() const {
    std::ostringstream oss;
    oss << "# LBM Configuration Schema\n"
        << "Domain.Dx: " << get_or<paramweave::DomainDxKey>(1.0f) << "\n"
        << "Physics.Re: " << get<paramweave::PhysicsReKey>() << "\n"
        << "Execution.MaxSteps: " << get_or<paramweave::ExecutionMaxstepsKey>(10000) << "\n";
    return oss.str();
}

} // namespace opencal::io
