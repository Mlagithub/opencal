#include <OpenCAL/pipeline/scheme_registry.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>

#include <stdexcept>
#include <string>

#include "compile_context.hpp"
#include "representation_compiler.hpp"

namespace opencal::pipeline
{

    SchemeRegistry &SchemeRegistry::instance()
    {
        static SchemeRegistry registry;
        return registry;
    }

    SchemeRegistry::SchemeRegistry()
    {
        // 每个表示在自己的编译单元里导出 compiler 束，注册表只做遍历，不出现
        // 表示名；新增表示只需多导出/注册一个束。
        for (const RepresentationCompiler *compiler :
             {&pdf_representation_compiler(), &moment_representation_compiler()})
            builders_.regist_value(compiler->representation, *compiler);
    }

    void SchemeRegistry::regist(RepresentationKind representation, RepresentationCompiler compiler)
    {
        if (!builders_.regist_value(representation, compiler))
            builders_.replace_value(representation, compiler);
    }

    bool SchemeRegistry::unregist(RepresentationKind representation)
    {
        return builders_.erase(representation);
    }

    bool SchemeRegistry::contains(RepresentationKind representation) const
    {
        return builders_.contains(representation);
    }

    RepresentationCompiler SchemeRegistry::compiler(RepresentationKind representation) const
    {
        if (!builders_.contains(representation))
            throw std::invalid_argument("SchemeRegistry: no compiler registered for the "
                                        "requested representation");
        const RepresentationCompiler compiler = builders_.try_create(representation);
        if (compiler.build == nullptr)
            throw std::invalid_argument("SchemeRegistry: representation compiler is incomplete");
        return compiler;
    }

    std::shared_ptr<core::IStepScheme> SchemeRegistry::create(SchemeBuildContext &ctx) const
    {
        const RepresentationCompiler bundle = compiler(ctx.spec.representation);
        return bundle.build(ctx);
    }

    void SchemeRegistry::prepare_assemblies(CompileContext &ctx) const
    {
        if (!ctx.refinement_enabled)
            return;
        const RepresentationCompiler bundle = compiler(ctx.spec.representation);
        ASSERT_ENSURE(bundle.prepare_fine_level != nullptr, ConfigValidationFailed,
                      "Domain.Refinement",
                      "the selected representation does not provide a fine-level assembly");
        bundle.prepare_fine_level(ctx);
    }

} // namespace opencal::pipeline
