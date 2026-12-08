#include <gtest/gtest.h>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>

#include <stdexcept>

namespace opencal {
namespace {

using core::RepresentationKind;

TEST(SchemeRegistry, StringRoundTrip) {
    EXPECT_EQ(pipeline::to_string(pipeline::SchemeKind::Pull), "Pull");
    EXPECT_EQ(pipeline::to_string(pipeline::SchemeKind::Home),
              "Home");
    EXPECT_EQ(pipeline::scheme_kind_from_string("Pull"),
              pipeline::SchemeKind::Pull);
    EXPECT_EQ(pipeline::scheme_kind_from_string("Home"),
              pipeline::SchemeKind::Home);
    EXPECT_THROW(pipeline::scheme_kind_from_string("Unknown"),
                 std::invalid_argument);
}

TEST(SchemeRegistry, CompatibilityMatrix) {
    EXPECT_TRUE(pipeline::is_combination_supported(
        RepresentationKind::Pdf, pipeline::SchemeKind::Pull));
    EXPECT_FALSE(pipeline::is_combination_supported(
        RepresentationKind::Pdf, pipeline::SchemeKind::Home));
    EXPECT_TRUE(pipeline::is_combination_supported(
        RepresentationKind::Moment, pipeline::SchemeKind::Home));
    EXPECT_FALSE(pipeline::is_combination_supported(
        RepresentationKind::Moment, pipeline::SchemeKind::Pull));
}

TEST(SchemeRegistry, RegistersBothRepresentations) {
    auto& registry = pipeline::scheme_registry();

    EXPECT_TRUE(registry.contains(
        {RepresentationKind::Pdf, pipeline::SchemeKind::Pull}));
    EXPECT_TRUE(registry.contains(
        {RepresentationKind::Moment, pipeline::SchemeKind::Home}));
    EXPECT_FALSE(registry.contains(
        {RepresentationKind::Pdf, pipeline::SchemeKind::Home}));
}

} // namespace
} // namespace opencal
