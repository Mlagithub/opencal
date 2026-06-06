#include <OpenCAL/io/config.hpp>

namespace opencal::io {

// =============================================================================
// LBMConfig implementation
// =============================================================================

void LBMConfig::load(const std::string& filepath) {
    try {
        param_.load(filepath);
        build_zones();
        OPENCAL_INFO("Successfully loaded LBM configuration from: ", filepath);
    } catch (const std::exception& e) {
        OPENCAL_ERROR("Failed to parse configuration file: ", filepath, " | ", e.what());
        throw kp::Assertor::ContractViolation("Configuration load failed: " + std::string(e.what()), ASSERT_CURRENT_SOURCE_LOCATION, "false");
    }
}

std::string LBMConfig::dynamics() const {
    auto phys = param_.view().subobj("Physics");
    if (phys.has_value()) return get_str(*phys, "Dynamics", "BGK");
    return "BGK";
}

std::string LBMConfig::sgs() const {
    auto phys = param_.view().subobj("Physics");
    if (phys.has_value()) return get_str(*phys, "Sgs", "None");
    return "None";
}

std::string LBMConfig::backend() const {
    auto exec = param_.view().subobj("Execution");
    if (exec.has_value()) return get_str(*exec, "Backend", "CpuSerial");
    return "CpuSerial";
}

std::string LBMConfig::force() const {
    auto phys = param_.view().subobj("Physics");
    if (phys.has_value()) return get_str(*phys, "Force", "None");
    return "None";
}

std::vector<std::string> LBMConfig::observers() const {
    std::vector<std::string> obs;
    auto exec = param_.view().subobj("Execution");
    if (!exec.has_value()) return obs;
    auto list = exec->subobj("Observers");
    if (!list.has_value()) return obs;
    auto arr = list->array_view();
    if (!arr.has_value()) return obs;
    for (size_t i = 0; i < arr->size(); ++i) {
        auto elem = list->at(i);
        if (elem.has_value()) {
            auto s = elem->get_string();
            if (s.has_value()) obs.push_back(*s);
        }
    }
    return obs;
}

void LBMConfig::compute_grid(float dx,
                  core::Index& Nx, core::Index& Ny, core::Index& Nz,
                  core::Vector<float, 3>& domain_min) const {
    float xmin = 1e30f, ymin = 1e30f, zmin = 1e30f;
    float xmax = -1e30f, ymax = -1e30f, zmax = -1e30f;
    bool found = false;

    for (const auto& z : zones_) {
        auto bb = z.bounding_box();
        // Skip Plane indicators (zero-area sentinel)
        if (z.geometry_type() == "Plane") continue;
        if (bb[0] == bb[3] && bb[1] == bb[4] && bb[2] == bb[5]) continue;

        xmin = std::min(xmin, bb[0]); ymin = std::min(ymin, bb[1]); zmin = std::min(zmin, bb[2]);
        xmax = std::max(xmax, bb[3]); ymax = std::max(ymax, bb[4]); zmax = std::max(zmax, bb[5]);
        found = true;
    }

    if (!found) {
        Nx = Ny = 1; Nz = 1; domain_min = {0,0,0}; return;
    }

    domain_min = {xmin, ymin, zmin};
    // dx == 1: Box coords are cell indices; N = max_idx + 1
    // dx != 1: Box coords are physical positions; N = ceil(span/dx)
    if (std::abs(dx - 1.0f) < 1e-6f) {
        Nx = std::max<core::Index>(1, static_cast<core::Index>(xmax - xmin) + 1);
        Ny = std::max<core::Index>(1, static_cast<core::Index>(ymax - ymin) + 1);
        Nz = std::max<core::Index>(1, static_cast<core::Index>(zmax - zmin) + 1);
    } else {
        // Round + 1 ensures Box max coordinate maps to a valid cell index.
        Nx = std::max<core::Index>(1, static_cast<core::Index>(
            std::llround(static_cast<double>(xmax - xmin) / dx) + 1));
        Ny = std::max<core::Index>(1, static_cast<core::Index>(
            std::llround(static_cast<double>(ymax - ymin) / dx) + 1));
        Nz = std::max<core::Index>(1, static_cast<core::Index>(
            std::llround(static_cast<double>(zmax - zmin) / dx) + 1));
    }
}

// --- Private helpers ---

std::string LBMConfig::get_str(const cfg::View& v, const char* key,
                               const char* def) {
    auto sub = v.subobj(key);
    if (!sub.has_value()) return def;
    auto s = sub->get_string();
    return s.has_value() ? *s : def;
}

double LBMConfig::get_num(const cfg::View& v, const char* key, double def) {
    auto sub = v.subobj(key);
    if (!sub.has_value()) return def;
    auto n = sub->get_number();
    return n.has_value() ? static_cast<double>(*n) : def;
}

float LBMConfig::at_num(const cfg::View& v, size_t i, float def) {
    auto elem = v.at(i);
    if (!elem.has_value()) return def;
    auto n = elem->get_number();
    return n.has_value() ? static_cast<float>(*n) : def;
}

void LBMConfig::build_zones() {
    zones_.clear();
    auto zv = param_.view("Zones");
    auto arr = zv.array_view();
    if (!arr.has_value()) return;

    for (size_t i = 0; i < arr->size(); ++i) {
        auto zv_i = zv.at(i);
        if (!zv_i.has_value()) continue;
        const auto& z = *zv_i;

        ZoneConfig zc;
        zc.name_          = get_str(z, "name");
        zc.boundary_kind_ = get_str(z, "boundary");
        zc.density_       = static_cast<float>(get_num(z, "density", 1.0));

        // Geometry
        auto g = z.subobj("geometry");
        if (!g.has_value()) continue;
        zc.geom_type_ = get_str(*g, "type");

        if (zc.geom_type_ == "Box") {
            auto mn = g->subobj("min"), mx = g->subobj("max");
            if (mn.has_value() && mx.has_value()) {
                zc.geom_ = {at_num(*mn,0), at_num(*mn,1), at_num(*mn,2),
                            at_num(*mx,0), at_num(*mx,1), at_num(*mx,2)};
            }
        } else if (zc.geom_type_ == "Plane") {
            auto o = g->subobj("origin"), n = g->subobj("normal");
            if (o.has_value() && n.has_value()) {
                zc.geom_ = {at_num(*o,0), at_num(*o,1), at_num(*o,2),
                            at_num(*n,0), at_num(*n,1), at_num(*n,2)};
            }
        } else if (zc.geom_type_ == "Cylinder") {
            auto c = g->subobj("center");
            float r = static_cast<float>(get_num(*g, "radius"));
            std::string ax = get_str(*g, "axis", "z");
            float af = (ax == "x") ? 0.f : (ax == "y") ? 1.f : 2.f;
            float h = static_cast<float>(get_num(*g, "height", 0.0));
            zc.geom_ = {c.has_value() ? at_num(*c,0) : 0.f,
                        c.has_value() ? at_num(*c,1) : 0.f,
                        c.has_value() ? at_num(*c,2) : 0.f,
                        r, af, h};
        } else if (zc.geom_type_ == "Sphere") {
            auto c = g->subobj("center");
            float r = static_cast<float>(get_num(*g, "radius"));
            zc.geom_ = {c.has_value() ? at_num(*c,0) : 0.f,
                        c.has_value() ? at_num(*c,1) : 0.f,
                        c.has_value() ? at_num(*c,2) : 0.f,
                        r, 0.f, 0.f};
        }

        // Velocity
        auto v = z.subobj("velocity");
        if (v.has_value()) {
            zc.velocity_ = {at_num(*v, 0), at_num(*v, 1), at_num(*v, 2)};
        }

        zones_.push_back(std::move(zc));
    }
}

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
