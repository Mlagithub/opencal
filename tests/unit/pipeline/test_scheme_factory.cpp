#include <OpenCAL/pipeline/scheme_registry.hpp>

#include <gtest/gtest.h>

#include <stdexcept>

namespace opencal
{
    namespace
    {

        namespace
        {
            std::shared_ptr<core::IStepScheme> fake_representation_build(
                pipeline::SchemeBuildContext &)
            {
                return nullptr;
            }
        } // namespace

        TEST(SchemeRegistry, RegistersBothRepresentations)
        {
            auto &registry = pipeline::SchemeRegistry::instance();

            EXPECT_TRUE(registry.contains(RepresentationKind::Pdf));
            EXPECT_TRUE(registry.contains(RepresentationKind::Moment));
        }

        /// 新增表示只需注册一个 compiler 束，不改注册表实现。
        TEST(SchemeRegistry, AcceptsRegisteredFakeRepresentationCompiler)
        {
            auto &registry = pipeline::SchemeRegistry::instance();
            const auto fake_kind = static_cast<RepresentationKind>(77);
            ASSERT_FALSE(registry.contains(fake_kind));

            registry.regist(fake_kind, pipeline::RepresentationCompiler{
                                           fake_kind, &fake_representation_build, nullptr});
            EXPECT_TRUE(registry.contains(fake_kind));
            EXPECT_EQ(registry.compiler(fake_kind).build, &fake_representation_build);

            EXPECT_TRUE(registry.unregist(fake_kind));
            EXPECT_FALSE(registry.contains(fake_kind));
            EXPECT_THROW(registry.compiler(fake_kind), std::invalid_argument);
        }

    } // namespace
} // namespace opencal
