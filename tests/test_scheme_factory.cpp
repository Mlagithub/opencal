#include <OpenCAL/pipeline/scheme_registry.hpp>

#include <gtest/gtest.h>

namespace opencal
{
    namespace
    {

        TEST(SchemeRegistry, RegistersBothRepresentations)
        {
            auto &registry = pipeline::SchemeRegistry::instance();

            EXPECT_TRUE(registry.contains(RepresentationKind::Pdf));
            EXPECT_TRUE(registry.contains(RepresentationKind::Moment));
        }

    } // namespace
} // namespace opencal
