#include <OpenCAL/pipeline/scheme_registry.hpp>

#include <OpenCAL/core/config.hpp>

#include <stdexcept>
#include <string>

namespace opencal::pipeline
{

    SchemeRegistry &SchemeRegistry::instance()
    {
        static SchemeRegistry registry;
        return registry;
    }

    SchemeRegistry::SchemeRegistry()
    {
        builders_.regist(RepresentationKind::Pdf,
                         [](SchemeBuildContext &ctx) { return SchemeRegistry::build_pdf(ctx); });
        builders_.regist(RepresentationKind::Moment,
                         [](SchemeBuildContext &ctx) { return SchemeRegistry::build_moment(ctx); });
    }

    bool SchemeRegistry::contains(RepresentationKind representation) const
    {
        return builders_.contains(representation);
    }

    std::shared_ptr<core::IStepScheme> SchemeRegistry::create(SchemeBuildContext &ctx) const
    {
        if (!builders_.contains(ctx.spec.representation))
        {
            throw std::invalid_argument(
                std::string("SchemeRegistry: no builder for representation ") +
                (ctx.spec.representation == RepresentationKind::Pdf ? "Pdf" : "Moment"));
        }
        return builders_.try_create(ctx.spec.representation, ctx);
    }

} // namespace opencal::pipeline
