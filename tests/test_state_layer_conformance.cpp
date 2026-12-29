// ============================================================================
//  test_state_layer_conformance.cpp — hot-path contract shared by representations
// ============================================================================
//
//  One conformance suite runs against every adapter that satisfies
//  `representation::StateLayer` (PDF single buffer, Moment double buffer and a
//  minimal fake representation).  The fake proves the concept does not depend
//  on either concrete storage layout; the static assertions pin the contract at
//  compile time.

#include <OpenCAL/core/force_velocity.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/observers/macro_snapshot.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/representation/state_layer.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <vector>

namespace opencal
{
    namespace
    {

        using core::Index;
        using core::real_t;
        using representation::LayerMacro;

        /// Minimal representation: three slots per node (rho, ux, uy), two
        /// parity layers stored in one flat vector.
        struct FakeLayerView
        {
            const std::vector<real_t> *data = nullptr;
            Index num_nodes = 0;
            int slots = 0;
            int parity = 0;

            LayerMacro<2> read_macro(Index i) const
            {
                const auto at = [&](int q) -> real_t
                { return (*data)[static_cast<std::size_t>(parity * slots + q) * num_nodes + i]; };
                LayerMacro<2> macro;
                macro.rho = at(0);
                macro.u[0] = at(1);
                macro.u[1] = at(2);
                return macro;
            }

            LayerMacro<2> physical_macro(Index i, const core::Vector<real_t, 3> &force) const
            {
                LayerMacro<2> macro = read_macro(i);
                real_t u_raw[2] = {macro.u[0], macro.u[1]};
                real_t f[2] = {force[0], force[1]};
                real_t u_phys[2] = {};
                core::effective_velocity_d<2>(macro.rho, u_raw, f, u_phys);
                macro.u[0] = u_phys[0];
                macro.u[1] = u_phys[1];
                return macro;
            }
        };

        class FakeLayer
        {
          public:
            static constexpr int kSlots = 3;

            explicit FakeLayer(Index n)
                : data_(static_cast<std::size_t>(2 * kSlots) * n, real_t(0)), num_nodes_(n)
            {
            }

            Index num_nodes() const
            {
                return num_nodes_;
            }

            static constexpr int num_slots()
            {
                return kSlots;
            }

            real_t read(Index i, int q, int parity) const
            {
                return data_[static_cast<std::size_t>(parity * kSlots + q) * num_nodes_ + i];
            }

            real_t &write(Index i, int q, int parity)
            {
                return data_[static_cast<std::size_t>(parity * kSlots + q) * num_nodes_ + i];
            }

            FakeLayerView layer(int parity) const
            {
                return FakeLayerView{&data_, num_nodes_, kSlots, parity};
            }

          private:
            std::vector<real_t> data_;
            Index num_nodes_;
        };

        // A polymorphic type must not satisfy the concept: the hot path never
        // goes through a virtual interface.
        struct VirtualLayer
        {
            virtual ~VirtualLayer() = default;
            virtual Index num_nodes() const = 0;
            static constexpr int num_slots()
            {
                return 1;
            }
            virtual real_t read(Index, int, int) const = 0;
            virtual real_t &write(Index, int, int) = 0;
            virtual LayerMacro<2> layer(int) const = 0;
        };

        static_assert(representation::StateLayer<FakeLayer>);
        static_assert(
            representation::StateLayer<representation::pdf::PdfStateLayer<core::lattice::D2Q9>>);
        static_assert(representation::StateLayer<
                      representation::moment::MomentStateLayer<2, real_t, real_t>>);
        static_assert(!representation::StateLayer<VirtualLayer>);

        /// Shared conformance suite: write/read round-trip at both parities and
        /// the macro state derived from a layer matches the expected mapping.
        template <class Layer, int D, class ExpectedMacro>
        void run_conformance(Layer &layer, Index num_nodes, int slots, ExpectedMacro expected)
        {
            EXPECT_EQ(layer.num_nodes(), num_nodes);
            EXPECT_EQ(Layer::num_slots(), slots);

            for (int parity = 0; parity < 2; ++parity)
            {
                for (Index i = 0; i < num_nodes; ++i)
                {
                    for (int q = 0; q < slots; ++q)
                    {
                        const real_t value = static_cast<real_t>(1 + i * 10 + q + parity * 100);
                        layer.write(i, q, parity) = value;
                    }
                }
                for (Index i = 0; i < num_nodes; ++i)
                {
                    std::vector<real_t> values(static_cast<std::size_t>(slots));
                    for (int q = 0; q < slots; ++q)
                    {
                        values[static_cast<std::size_t>(q)] = layer.read(i, q, parity);
                        EXPECT_EQ(layer.read(i, q, parity),
                                  static_cast<real_t>(1 + i * 10 + q + parity * 100));
                    }
                    const LayerMacro<D> expected_macro = expected(values);
                    const LayerMacro<D> actual = layer.layer(parity).read_macro(i);
                    EXPECT_EQ(actual.rho, expected_macro.rho);
                    for (int d = 0; d < D; ++d)
                        EXPECT_EQ(actual.u[d], expected_macro.u[d]);
                }
            }
        }

        TEST(StateLayerConformance, FakeRepresentationPassesSuite)
        {
            constexpr Index kNodes = 5;
            FakeLayer layer(kNodes);
            run_conformance<FakeLayer, 2>(layer, kNodes, FakeLayer::kSlots,
                                          [](const std::vector<real_t> &v)
                                          {
                                              LayerMacro<2> m;
                                              m.rho = v[0];
                                              m.u[0] = v[1];
                                              m.u[1] = v[2];
                                              return m;
                                          });
        }

        TEST(StateLayerConformance, PdfAdapterPassesSuite)
        {
            using Lattice = core::lattice::D2Q9;
            constexpr Index kNodes = 6;
            domain::FieldStorage storage(kNodes, static_cast<Index>(Lattice::Q));
            representation::pdf::PdfView<Lattice> view(storage, kNodes, 1, 1);
            representation::pdf::PdfStateLayer<Lattice> layer(view);

            run_conformance<representation::pdf::PdfStateLayer<Lattice>, Lattice::D>(
                layer, kNodes, Lattice::Q,
                [](const std::vector<real_t> &v)
                {
                    LayerMacro<Lattice::D> m;
                    real_t rho = 0;
                    core::Vector<real_t, Lattice::D> momentum{};
                    for (int q = 0; q < Lattice::Q; ++q)
                    {
                        rho += v[static_cast<std::size_t>(q)];
                        for (int d = 0; d < Lattice::D; ++d)
                            momentum[d] += v[static_cast<std::size_t>(q)] *
                                           static_cast<real_t>(Lattice::c_at(q, d));
                    }
                    m.rho = rho;
                    const real_t inv_rho = real_t(1) / rho;
                    for (int d = 0; d < Lattice::D; ++d)
                        m.u[d] = momentum[d] * inv_rho;
                    return m;
                });
        }

        TEST(StateLayerConformance, PdfAdapterParityAliasesOppositeSlot)
        {
            using Lattice = core::lattice::D2Q9;
            constexpr Index kNodes = 3;
            domain::FieldStorage storage(kNodes, static_cast<Index>(Lattice::Q));
            representation::pdf::PdfView<Lattice> view(storage, kNodes, 1, 1);
            representation::pdf::PdfStateLayer<Lattice> layer(view);

            // AA layout: the slot holding direction q at parity 0 is the slot
            // holding the opposite direction at parity 1.
            for (int q = 0; q < Lattice::Q; ++q)
            {
                layer.write(1, q, 0) = static_cast<real_t>(100 + q);
                EXPECT_EQ(layer.read(1, Lattice::opp_at(q), 1), static_cast<real_t>(100 + q));
            }
        }

        TEST(StateLayerConformance, MomentAdapterPassesSuite)
        {
            constexpr Index kNodes = 4;
            constexpr int D = 2;
            representation::moment::MomentStorage<D, real_t, real_t> storage(kNodes);
            representation::moment::MomentStateLayer<D, real_t, real_t> layer(storage, 0);

            run_conformance<representation::moment::MomentStateLayer<D, real_t, real_t>, D>(
                layer, kNodes,
                representation::moment::MomentLayout<D>::n_macro +
                    representation::moment::MomentLayout<D>::n_pi,
                [](const std::vector<real_t> &v)
                {
                    LayerMacro<D> m;
                    m.rho = v[0];
                    m.u[0] = v[1];
                    m.u[1] = v[2];
                    return m;
                });
        }

        TEST(StateLayerConformance, MomentLayerSelectsCurrentAndNext)
        {
            constexpr Index kNodes = 2;
            constexpr int D = 2;
            using Storage = representation::moment::MomentStorage<D, real_t, real_t>;
            Storage storage(kNodes);
            representation::moment::MomentStateLayer<D, real_t, real_t> layer(storage, 0);

            layer.write(0, 0, 1) = real_t(7);
            EXPECT_EQ(layer.read(0, 0, 1), real_t(7));
            EXPECT_EQ(layer.read(0, 0, 0), real_t(0));
            EXPECT_EQ(storage.next().macro.component(0)[0], real_t(7));
            EXPECT_EQ(storage.current().macro.component(0)[0], real_t(0));

            // After the scheme flips the storage the adapter is stale until it
            // is told the new parity: the mismatch is detectable instead of
            // silently reading the other layer.
            storage.swap();
            EXPECT_TRUE(layer.stale());
            layer.set_parity(1);
            EXPECT_FALSE(layer.stale());
            EXPECT_EQ(layer.read(0, 0, 1), real_t(7));
            EXPECT_EQ(storage.current().macro.component(0)[0], real_t(7));
        }

        TEST(StateLayerConformance, PhysicalMacroMatchesMacroViewUnderForce)
        {
            using Lattice = core::lattice::D2Q9;
            constexpr Index kNodes = 4;
            domain::FieldStorage pdf_storage(kNodes, static_cast<Index>(Lattice::Q));
            representation::pdf::PdfView<Lattice> view(pdf_storage, kNodes, 1, 1);
            representation::pdf::PdfStateLayer<Lattice> layer(view);

            for (Index i = 0; i < kNodes; ++i)
                for (int q = 0; q < Lattice::Q; ++q)
                    layer.write(i, q, 0) = real_t(0.02) * static_cast<real_t>(q + 1) +
                                           real_t(0.001) * static_cast<real_t>(i);

            domain::FieldStorage macro_storage(kNodes, 4);
            representation::pdf::MacroView macro(macro_storage, kNodes, 1, 1);
            const core::Vector<real_t, Lattice::D> force{real_t(0.01), real_t(-0.02)};

            for (Index i = 0; i < kNodes; ++i)
            {
                std::array<real_t, Lattice::Q> f{};
                for (int q = 0; q < Lattice::Q; ++q)
                    f[static_cast<std::size_t>(q)] = layer.read(i, q, 0);
                real_t rho = 0;
                real_t u[Lattice::D] = {};
                dynamics::DefaultMacroCompute<Lattice>{}.compute_and_write_macro(
                    f.data(), i, nullptr, rho, u, macro, force);

                const core::Vector<real_t, 3> force3{force[0], force[1], real_t(0)};
                const LayerMacro<Lattice::D> phys = layer.layer(0).physical_macro(i, force3);
                EXPECT_EQ(phys.rho, macro.rho(i));
                EXPECT_EQ(phys.u[0], macro.ux(i));
                EXPECT_EQ(phys.u[1], macro.uy(i));
            }
        }

        TEST(StateLayerConformance, MomentPhysicalMacroAppliesHalfForce)
        {
            constexpr Index kNodes = 2;
            constexpr int D = 2;
            using Storage = representation::moment::MomentStorage<D, real_t, real_t>;
            Storage storage(kNodes);
            representation::moment::MomentStateLayer<D, real_t, real_t> layer(storage, 0);
            layer.write(0, 0, 0) = real_t(2);   // rho
            layer.write(0, 1, 0) = real_t(0.1); // ux
            layer.write(0, 2, 0) = real_t(-0.2);

            const core::Vector<real_t, 3> force{real_t(0.4), real_t(-0.8), real_t(0)};
            const LayerMacro<D> macro = layer.layer(0).read_macro(0);
            const LayerMacro<D> phys = layer.layer(0).physical_macro(0, force);
            EXPECT_EQ(macro.rho, real_t(2));
            EXPECT_EQ(macro.u[0], real_t(0.1));
            EXPECT_EQ(macro.u[1], real_t(-0.2));
            EXPECT_EQ(phys.u[0], macro.u[0] + force[0] / (real_t(2) * macro.rho));
            EXPECT_EQ(phys.u[1], macro.u[1] + force[1] / (real_t(2) * macro.rho));
        }

        TEST(StateLayerConformance, MacroReadReflectsSlotWrite)
        {
            constexpr Index kNodes = 3;
            FakeLayer layer(kNodes);
            layer.write(1, 0, 0) = real_t(2);
            layer.write(1, 1, 0) = real_t(0.5);
            layer.write(1, 2, 0) = real_t(0.25);
            EXPECT_EQ(layer.layer(0).read_macro(1).u[0], real_t(0.5));

            // The concept caches nothing: a slot written after a read is what
            // the next read derives from.
            layer.write(1, 1, 0) = real_t(-0.5);
            EXPECT_EQ(layer.layer(0).read_macro(1).u[0], real_t(-0.5));
        }

        TEST(StateLayerConformance, SnapshotTagBindsStepAndParity)
        {
            struct SnapshotState : domain::FieldStorage
            {
                SnapshotState(Index nodes, Index) : domain::FieldStorage(nodes, 4)
                {
                }
            };
            using Snapshot = observers::MacroSnapshot<SnapshotState, observers::MacroSnapshotView>;
            Snapshot snapshot(2, 1, 1, 1);

            auto &view = snapshot.prepare();
            view.rho(0) = real_t(1.5);
            snapshot.mark(7, 0);
            EXPECT_TRUE(snapshot.matches(7, 0));
            EXPECT_FALSE(snapshot.matches(8, 0));
            EXPECT_FALSE(snapshot.matches(7, 1));
            ASSERT_TRUE(snapshot.at(7, 0).has_value());
            EXPECT_FALSE(snapshot.at(8, 0).has_value());

            // A rebuild clears the tag before writing: a half-written buffer
            // belongs to no step.
            (void)snapshot.prepare();
            EXPECT_FALSE(snapshot.matches(7, 0));
        }

        TEST(StateLayerConformance, MomentCheckpointRoundTrip)
        {
            constexpr Index kNodes = 3;
            constexpr int D = 2;
            using Storage = representation::moment::MomentStorage<D, real_t, real_t>;
            Storage source(kNodes);
            Storage target(kNodes);
            representation::moment::MomentStateLayer<D, real_t, real_t> source_layer(source, 0);
            representation::moment::MomentStateLayer<D, real_t, real_t> target_layer(target, 0);

            for (int parity = 0; parity < 2; ++parity)
                for (Index i = 0; i < kNodes; ++i)
                    for (int q = 0; q < source_layer.num_slots(); ++q)
                        source_layer.write(i, q, parity) = real_t(1 + i * 10 + q + parity * 100);

            // Serialise both layers through a flat byte buffer and restore.
            std::vector<char> bytes;
            const auto append_layer =
                [&](const representation::moment::MomentState<D, real_t, real_t> &st)
            {
                for (int c = 0; c < source_layer.num_slots(); ++c)
                {
                    const real_t *data =
                        c < representation::moment::MomentLayout<D>::n_macro
                            ? st.macro.component(static_cast<Index>(c))
                            : st.pi.component(static_cast<Index>(
                                  c - representation::moment::MomentLayout<D>::n_macro));
                    const char *raw = reinterpret_cast<const char *>(data);
                    bytes.insert(bytes.end(), raw, raw + sizeof(real_t) * kNodes);
                }
            };
            append_layer(source.state(0));
            append_layer(source.state(1));

            const char *cursor = bytes.data();
            const auto read_layer = [&](representation::moment::MomentState<D, real_t, real_t> &st)
            {
                for (int c = 0; c < source_layer.num_slots(); ++c)
                {
                    real_t *data = c < representation::moment::MomentLayout<D>::n_macro
                                       ? st.macro.component(static_cast<Index>(c))
                                       : st.pi.component(static_cast<Index>(
                                             c - representation::moment::MomentLayout<D>::n_macro));
                    std::memcpy(data, cursor, sizeof(real_t) * kNodes);
                    cursor += sizeof(real_t) * kNodes;
                }
            };
            read_layer(target.state(0));
            read_layer(target.state(1));

            for (int parity = 0; parity < 2; ++parity)
                for (Index i = 0; i < kNodes; ++i)
                    for (int q = 0; q < source_layer.num_slots(); ++q)
                        EXPECT_EQ(target_layer.read(i, q, parity), source_layer.read(i, q, parity));
        }

    } // namespace
} // namespace opencal
