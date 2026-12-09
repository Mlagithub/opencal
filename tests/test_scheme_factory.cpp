#include <gtest/gtest.h>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>

#include <stdexcept>

namespace opencal {
namespace {

TEST(SchemeRegistry, StringRoundTrip) {
    EXPECT_EQ(pipeline::to_string(SchemeKind::Pull), "Pull");
    EXPECT_EQ(pipeline::to_string(SchemeKind::Home),
              "Home");
    EXPECT_EQ(pipeline::scheme_kind_from_string("Pull"),
              SchemeKind::Pull);
    EXPECT_EQ(pipeline::scheme_kind_from_string("Home"),
              SchemeKind::Home);
    EXPECT_THROW(pipeline::scheme_kind_from_string("Unknown"),
                 std::invalid_argument);
}

TEST(SchemeRegistry, CompatibilityMatrix) {
    EXPECT_TRUE(pipeline::is_combination_supported(
        RepresentationKind::Pdf, SchemeKind::Pull));
    EXPECT_FALSE(pipeline::is_combination_supported(
        RepresentationKind::Pdf, SchemeKind::Home));
    EXPECT_TRUE(pipeline::is_combination_supported(
        RepresentationKind::Moment, SchemeKind::Home));
    EXPECT_FALSE(pipeline::is_combination_supported(
        RepresentationKind::Moment, SchemeKind::Pull));
}

TEST(SchemeRegistry, RegistersBothRepresentations) {
    auto& registry = pipeline::scheme_registry();

    EXPECT_TRUE(registry.contains(
        {RepresentationKind::Pdf, SchemeKind::Pull}));
    EXPECT_TRUE(registry.contains(
        {RepresentationKind::Moment, SchemeKind::Home}));
    EXPECT_FALSE(registry.contains(
        {RepresentationKind::Pdf, SchemeKind::Home}));
}

} // namespace
} // namespace opencal
