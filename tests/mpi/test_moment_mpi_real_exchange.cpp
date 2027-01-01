#include "mpi_halo_test_helpers.hpp"

TEST(MpiRealTwo, MomentPeriodicCrossRankAndLocalCopy)
{
    run_moment_real_exchange<core::lattice::D3Q27>({{0, 2}, {1, 3}}, {2, 2, 1}, 4, 4, 2,
                                                   /*periodic_x=*/true, /*periodic_y=*/false,
                                                   /*periodic_z=*/false, 2, "moment-two-rank");
}

TEST(MpiRealTwo, PdfD2Q9CrossRank)
{
    run_pdf_real_exchange<core::lattice::D2Q9>({{0}, {1}}, {2, 1, 1}, 4, 2, 1,
                                               /*periodic_x=*/false, /*periodic_y=*/false,
                                               /*periodic_z=*/false, 2, LatticeTag::D2Q9,
                                               "pdf-d2q9");
}

TEST(MpiRealTwo, PdfD3Q19CrossRankAndLocalCopy)
{
    run_pdf_real_exchange<core::lattice::D3Q19>({{0, 2}, {1, 3}}, {2, 2, 1}, 4, 4, 2,
                                                /*periodic_x=*/true, /*periodic_y=*/false,
                                                /*periodic_z=*/false, 2, LatticeTag::D3Q19,
                                                "pdf-d3q19");
}

TEST(MpiRealFour, MomentPeriodicCorners)
{
    run_moment_real_exchange<core::lattice::D3Q27>({{0}, {1}, {2}, {3}}, {2, 2, 1}, 4, 4, 2,
                                                   /*periodic_x=*/true, /*periodic_y=*/true,
                                                   /*periodic_z=*/false, 4, "moment-four-rank");
}

TEST(MpiRealFour, PdfD3Q19PeriodicCorners)
{
    run_pdf_real_exchange<core::lattice::D3Q19>(
        {{0}, {1}, {2}, {3}}, {2, 2, 1}, 4, 4, 2, /*periodic_x=*/true, /*periodic_y=*/true,
        /*periodic_z=*/false, 4, LatticeTag::D3Q19, "pdf-four-rank");
}

