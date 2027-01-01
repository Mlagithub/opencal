#pragma once

#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>

#include <memory>
#include <optional>

namespace opencal::test_support
{
    using opencal::core::Index;
    using opencal::core::real_t;

        /// 一块带常驻宏观场的 PDF 块，用来构造「部分块可采样」的装配。
        inline opencal::SimulationAssembly::BlockState make_macro_block(Index nx, Index ny)
        {
            opencal::SimulationAssembly::BlockState blk;
            blk.nx = nx;
            blk.ny = ny;
            blk.nz = 1;
            auto storage = std::make_shared<opencal::domain::FieldStorage>(nx * ny, 4);
            auto &d = blk.distributions.emplace_back();
            d.name = "fluid";
            d.lattice_tag = opencal::LatticeTag::D2Q9;
            d.representation = opencal::RepresentationKind::Pdf;
            d.has_macro_fields = true;
            d.has_force_field = false;
            d.macro_storage = storage;
            d.macro_view.emplace(*storage, nx, ny, 1);
            return blk;
        }

        /// 一块没有分布、因而没有宏观视图的块：块域本身合法，只缺宏观场。
        inline opencal::SimulationAssembly::BlockState make_plain_block(Index nx, Index ny)
        {
            opencal::SimulationAssembly::BlockState blk;
            blk.nx = nx;
            blk.ny = ny;
            blk.nz = 1;
            return blk;
        }

        /// 往块里追加一个带宏观场的独立分布，用来区分「同一块的不同分布」。
        inline void add_macro_distribution(opencal::SimulationAssembly::BlockState &blk)
        {
            auto storage =
                std::make_shared<opencal::domain::FieldStorage>(blk.nx * blk.ny * blk.nz, 4);
            auto &d = blk.distributions.emplace_back();
            d.name = "aux";
            d.lattice_tag = opencal::LatticeTag::D2Q9;
            d.representation = opencal::RepresentationKind::Pdf;
            d.has_macro_fields = true;
            d.has_force_field = false;
            d.macro_storage = storage;
            d.macro_view.emplace(*storage, blk.nx, blk.ny, blk.nz);
        }

        /// 把一块某个分布的宏观场填成常量，便于按（块, 分布）区分返回的是哪一份。
        inline void fill_macro(opencal::SimulationAssembly::BlockState &blk, std::size_t distribution,
                        real_t rho, real_t ux)
        {
            auto &view = *blk.distributions[distribution].macro_view;
            for (Index i = 0; i < view.num_nodes(); ++i)
            {
                view.rho(i) = rho;
                view.ux(i) = ux;
                view.uy(i) = real_t(0);
                view.uz(i) = real_t(0);
            }
        }

} // namespace opencal::test_support
