#include <gtest/gtest.h>
#include <OpenCAL/continuous/core/vector.hpp>
#include <OpenCAL/continuous/core/particle.hpp>
#include <OpenCAL/continuous/core/particle_system.hpp>
#include <OpenCAL/continuous/core/spatial_hash_grid.hpp>

using namespace OpenCAL;
namespace OpenCAL { namespace Discrete {} namespace Continuous {} }
using namespace OpenCAL::Discrete;
using namespace OpenCAL::Continuous;

TEST(ContinuousTest, VectorMath) {
    Vector2f a(1.0f, 2.0f);
    Vector2f b(3.0f, 4.0f);

    Vector2f c = a + b;
    EXPECT_FLOAT_EQ(c[0], 4.0f);
    EXPECT_FLOAT_EQ(c[1], 6.0f);

    Vector2f d = b - a;
    EXPECT_FLOAT_EQ(d[0], 2.0f);
    EXPECT_FLOAT_EQ(d[1], 2.0f);

    Vector2f e = a * 2.0f;
    EXPECT_FLOAT_EQ(e[0], 2.0f);
    EXPECT_FLOAT_EQ(e[1], 4.0f);

    EXPECT_FLOAT_EQ(a.dot(b), 11.0f);
    EXPECT_FLOAT_EQ(Vector2f(3.0f, 4.0f).length(), 5.0f);
}

TEST(ContinuousTest, ParticleSystemIntegrator) {
    ParticleSystem<float, 2> ps;
    Particle<float, 2> p1({0.0f, 0.0f});
    p1.mass = 1.0f;
    p1.force = {10.0f, 0.0f}; // F=m*a -> a=10 -> v=10*dt
    
    ps.addParticle(p1);
    
    ps.integrateEuler(0.1f);
    
    auto& p = ps.getParticles()[0];
    EXPECT_FLOAT_EQ(p.vel[0], 1.0f); // 10 * 0.1
    EXPECT_FLOAT_EQ(p.pos[0], 0.1f); // 0 + 1 * 0.1
    EXPECT_FLOAT_EQ(p.force[0], 0.0f); // Force resets
}

TEST(ContinuousTest, SpatialHashGrid) {
    SpatialHashGrid<float, 2> grid(2.0f); // cells of 2x2
    
    grid.insert(0, {0.5f, 0.5f}); // cell 0,0
    grid.insert(1, {1.5f, 0.5f}); // cell 0,0
    grid.insert(2, {2.5f, 2.5f}); // cell 1,1
    grid.insert(3, {-0.5f, -0.5f}); // cell -1,-1
    
    auto idx0 = grid.getCellIndex({0.5f, 0.5f});
    EXPECT_EQ(idx0[0], 0);
    EXPECT_EQ(idx0[1], 0);
    
    auto idx1 = grid.getCellIndex({2.5f, 2.5f});
    EXPECT_EQ(idx1[0], 1);
    EXPECT_EQ(idx1[1], 1);

    auto idx2 = grid.getCellIndex({-0.5f, -0.5f});
    EXPECT_EQ(idx2[0], -1);
    EXPECT_EQ(idx2[1], -1);

    // Query neighbors for a point in 0,0 should find particles in (0,0), (1,1), (-1,-1) 
    // because they are all adjacent (difference <= 1 in each dimension)
    auto neighbors = grid.queryNeighbors({0.0f, 0.0f});
    
    // We expect to find 4 neighbors (indices 0, 1, 2, 3)
    EXPECT_EQ(neighbors.size(), 4);
    
    // Test a point far away
    auto far_neighbors = grid.queryNeighbors({10.0f, 10.0f});
    EXPECT_EQ(far_neighbors.size(), 0);
}
