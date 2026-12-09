#include <gtest/gtest.h>

#include <OpenCAL/pipeline/scheme_registry.hpp>

namespace opencal {
namespace {

TEST(SchemeRegistry, RegistersBothRepresentations) {
    auto& registry = pipeline::SchemeRegistry::instance();

    EXPECT_TRUE(registry.contains(RepresentationKind::Pdf));
    EXPECT_TRUE(registry.contains(RepresentationKind::Moment));
}

} // namespace
} // namespace opencal
