#include <OpenCAL/pipeline/scheme_registry.hpp>

#include <stdexcept>
#include <string>

namespace opencal::pipeline {

SchemeKind scheme_kind_from_string(std::string_view name)
{
    if (name == "Pull")
        return SchemeKind::Pull;
    if (name == "Home")
        return SchemeKind::Home;
    throw std::invalid_argument("unknown scheme: " + std::string(name));
}

const char *to_string(SchemeKind kind)
{
    switch (kind) {
    case SchemeKind::Pull:
        return "Pull";
    case SchemeKind::Home:
        return "Home";
    }
    return "Unknown";
}

SchemeRegistry& scheme_registry()
{
    return SchemeRegistry::instance();
}

bool is_combination_supported(core::RepresentationKind representation,
                              SchemeKind scheme)
{
    return scheme_registry().contains({representation, scheme});
}

SchemeBuildResult create_scheme(core::RepresentationKind representation,
                                SchemeKind scheme,
                                SchemeBuildContext& ctx)
{
    if (!is_combination_supported(representation, scheme)) {
        throw std::invalid_argument(
            std::string("SchemeRegistry: no builder for representation ") +
            (representation == core::RepresentationKind::Pdf ? "Pdf" : "Moment") +
            " / scheme " + to_string(scheme));
    }
    return scheme_registry().create({representation, scheme}, ctx);
}

namespace {

OPENCAL_REGISTER_BUILDER(
    scheme_registry(),
    (SchemeKey{core::RepresentationKind::Pdf, SchemeKind::Pull}),
    build_pdf_scheme, pdf_pull);

OPENCAL_REGISTER_BUILDER(
    scheme_registry(),
    (SchemeKey{core::RepresentationKind::Moment, SchemeKind::Home}),
    build_moment_scheme, moment_home);

} // namespace

} // namespace opencal::pipeline
