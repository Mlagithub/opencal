#include <OpenCAL/pipeline/scheme_registry.hpp>

#include <OpenCAL/core/config.hpp>

#include <stdexcept>
#include <string>

namespace opencal::pipeline {

SchemeRegistry& SchemeRegistry::instance()
{
    static SchemeRegistry registry;
    return registry;
}

SchemeRegistry::SchemeRegistry()
{
    builders_[RepresentationKind::Pdf] = &SchemeRegistry::build_pdf;
    builders_[RepresentationKind::Moment] = &SchemeRegistry::build_moment;
}

bool SchemeRegistry::contains(RepresentationKind representation) const
{
    return builders_.find(representation) != builders_.end();
}

std::shared_ptr<core::IStepScheme>
SchemeRegistry::create(SchemeBuildContext& ctx) const
{
    const auto it = builders_.find(ctx.spec.representation);
    if (it == builders_.end())
    {
        throw std::invalid_argument(
            std::string("SchemeRegistry: no builder for representation ") +
            (ctx.spec.representation == RepresentationKind::Pdf ? "Pdf"
                                                                : "Moment"));
    }
    return it->second(ctx);
}

} // namespace opencal::pipeline
