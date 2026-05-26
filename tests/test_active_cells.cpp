#include <gtest/gtest.h>
#include <OpenCAL/optimization/active_cells.hpp>

using namespace OpenCAL;

TEST(ActiveCellsTest, NaiveAddRemove) {
    Domain2D d(10, 10);
    ActiveCellsNaive<2> tracker(&d);

    EXPECT_EQ(tracker.getActiveCells().size(), 0);

    // Add a cell
    tracker.add(Coordinate2D(5, 5));
    tracker.update();
    ASSERT_EQ(tracker.getActiveCells().size(), 1);
    EXPECT_EQ(tracker.getActiveCells()[0], Coordinate2D(5, 5));

    // Add another cell
    tracker.add(Coordinate2D(2, 2));
    tracker.update();
    EXPECT_EQ(tracker.getActiveCells().size(), 2);

    // Remove first cell
    tracker.remove(Coordinate2D(5, 5));
    tracker.update();
    ASSERT_EQ(tracker.getActiveCells().size(), 1);
    EXPECT_EQ(tracker.getActiveCells()[0], Coordinate2D(2, 2));

    // Try to add a cell twice
    tracker.add(Coordinate2D(1, 1));
    tracker.add(Coordinate2D(1, 1));
    tracker.update();
    // Size should be 2 because (2,2) and (1,1)
    EXPECT_EQ(tracker.getActiveCells().size(), 2);
}

TEST(ActiveCellsTest, OutOfBounds) {
    Domain2D d(5, 5);
    ActiveCellsNaive<2> tracker(&d);

    // Attempting to add an out of bounds cell should be ignored safely
    tracker.add(Coordinate2D(10, 10));
    tracker.update();
    EXPECT_EQ(tracker.getActiveCells().size(), 0);
}
