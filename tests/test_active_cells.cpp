#include <gtest/gtest.h>
#include <OpenCAL/discrete/optimization/active_cells.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

TEST(ActiveCellsTest, NaiveAddRemove) {
    Domain2D d(10, 10);
    ActiveCellsNaive<2> tracker(&d);

    EXPECT_EQ(tracker.getActiveCells().size(), 0);

    // Add a cell
    auto idx55 = d.getIndexFlat(Coordinate2D(5, 5)).value();
    tracker.add(idx55);
    tracker.update();
    ASSERT_EQ(tracker.getActiveCells().size(), 1);
    EXPECT_EQ(tracker.getActiveCells()[0], idx55);

    // Add another cell
    auto idx22 = d.getIndexFlat(Coordinate2D(2, 2)).value();
    tracker.add(idx22);
    tracker.update();
    EXPECT_EQ(tracker.getActiveCells().size(), 2);

    // Remove first cell
    tracker.remove(idx55);
    tracker.update();
    ASSERT_EQ(tracker.getActiveCells().size(), 1);
    EXPECT_EQ(tracker.getActiveCells()[0], idx22);

    // Try to add a cell twice
    auto idx11 = d.getIndexFlat(Coordinate2D(1, 1)).value();
    tracker.add(idx11);
    tracker.add(idx11);
    tracker.update();
    // Size should be 2 because (2,2) and (1,1)
    EXPECT_EQ(tracker.getActiveCells().size(), 2);
}

TEST(ActiveCellsTest, OutOfBounds) {
    Domain2D d(5, 5);
    ActiveCellsNaive<2> tracker(&d);

    // Attempting to add an out of bounds cell should be ignored safely
    auto idx = d.getIndexFlat(Coordinate2D(10, 10));
    if (idx) {
        tracker.add(*idx);
    }
    tracker.update();
    EXPECT_EQ(tracker.getActiveCells().size(), 0);
}
