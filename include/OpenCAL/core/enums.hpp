#pragma once

#include <cstdint>

namespace opencal
{

    /**
     * @brief Identifies the per-node state layout used by a scheme.
     *
     * The value is resolved on the cold path: it selects storage allocation,
     * halo packing, and checkpoint layout before any node is processed.
     */
    enum class RepresentationKind : std::uint8_t
    {
        Pdf,
        Moment
    };

    /// Runtime backend choice.  The value is read once per stage, never per node.
    enum class BackendKind
    {
        CpuSerial,
        CpuOmp,
        Cuda,
    };

    /// Split of the in-place streaming pass around the halo/boundary stages.
    /// `InnerEdges` handles edges between two inner nodes before the halo wait,
    /// so the inner collision can overlap communication; `RemainingEdges`
    /// handles every other edge after boundaries have written their states.
    enum class PdfStreamPhase : std::uint8_t
    {
        InnerEdges,
        RemainingEdges,
    };

    // ============================================================================
    //  GpuCollisionParamType — device parameter POD category
    // ============================================================================
    //  Each collision model maps to one of these device parameter types.
    //  gpu_compiler.cpp uses this (instead of a fragile string chain) to construct
    //  and upload the correct parameter POD for the GPU kernel.

    enum class GpuCollisionParamType : int
    {
        Bgk,      // DeviceBgkParams  (BGK, Regularized, Smagorinsky, Wale, CentralMoment)
        Trt,      // DeviceTrtParams
        Mrt,      // DeviceMrtParams
        Cumulant, // DeviceCumulantParams
    };

    /// Physical role of a boundary condition, independent of its implementation.
    enum class BoundaryRole
    {
        Wall,
        Inlet,
        Outlet,
        Symmetry,
        Periodic,
        Pressure,
        ImmersedBoundary,
        Other
    };

    /// Physical condition of a boundary patch.  This is the only identity a
    /// zone carries: configuration spellings, the distribution registry, the
    /// moment registry and the device registry all select on these values, so
    /// a condition cannot be known under one name on one path and another name
    /// elsewhere.
    ///
    /// VelocityInlet and NeeVelocityInlet prescribe the same quantity through
    /// different reconstruction stencils; they are separate kinds because the
    /// stencils produce different results and a configuration must be able to
    /// ask for a specific one.
    enum class BoundaryKind
    {
        VelocityInlet,
        NeeVelocityInlet,
        ZeroGradientOutlet,
        ConvectiveOutlet,
        PressureOutlet,
        Symmetry,
        Periodic,
        BounceBack,
        MovingWall,
        CurvedWall,
    };

    /**
     * @brief Logical operations of one update step.
     *
     * Names describe the operation rather than the storage layout, so the same
     * vocabulary applies to different representations. A backend may fuse
     * adjacent stages or omit optional ones when lowering the schedule.
     */
    enum class StepStage : std::uint8_t
    {
        Reconstruct,
        Collide,
        /// Posts asynchronous halo transfers without waiting for completion.
        BeginHalo,
        /// Gather batch whose source stencil stays inside the local block memory
        /// (no ghost cells), run between BeginHalo and EndHalo to overlap with
        /// the in-flight halo transfers.
        StreamInterior,
        /// Collision batch whose neighbour reads stay inside the local owned region.
        InnerCollision,
        /// Waits for posted halo transfers and unpacks the received ghost values.
        EndHalo,
        Stream,
        ApplyBoundary,
        /// Collision batch that may read ghost values supplied by EndHalo.
        OuterCollision,
        EvaluateMoments,
        Swap,
        /// Fused collide-and-stream update used when a scheme cannot separate them.
        Update
    };

    // Element type physically stored in a field buffer.
    // F64/F32 are plain floating point; I16 is a quantized (codec-based) layout.
    enum class StorageKind : std::uint8_t
    {
        F64 = 0,
        F32 = 1,
        I16 = 2
    };

    /**
     * @brief Represents the physical nature of a lattice node.
     *
     * Used during preprocessing and iteration. In the performance-critical hot
     * path, nodes are iterated via IndexLists rather than branching on NodeFlag.
     *
     * The enum values are deliberately contiguous starting from 0 so that
     * NodeFlag::COUNT can be used as a compile-time array size constant.
     * New types MUST be added before COUNT.
     */
    enum class NodeFlag : uint8_t
    {
        // --- Fluid ---
        FLUID = 0, ///< Bulk fluid node

        // --- Wall boundaries ---
        SOLID_BOUNCE_BACK = 1, ///< Solid node (no-slip, standard half-way bounce-back)
        MOVING_WALL = 2,       ///< Moving no-slip wall (momentum-augmented bounce-back)
        SOLID_CURVED = 3,      ///< Curved solid boundary (requires SurfaceData: q, normal)

        // --- Inlet / Outlet ---
        INLET_VELOCITY = 4, ///< Velocity inlet (Dirichlet on u, density extrapolated)
        INLET_PRESSURE = 5, ///< Pressure inlet/outlet (Dirichlet on ρ, velocity extrapolated)
        OUTLET = 6,         ///< Outflow boundary (Neumann / zero-gradient)

        // --- Symmetry / Periodic ---
        SYMMETRY = 7, ///< Free-slip / symmetry plane (specular reflection)
        PERIODIC = 8, ///< Periodic boundary (modulo indexing)

        // --- Domain envelope ---
        /// 物理域外侧的一层包络。它没有发送方，永远不被填充，也不能当作
        /// 可用邻居读取；碰撞拉取时与“越出数组”走同一条壁面闭合。
        PHYSICAL_ENVELOPE = 9,

        // --- Sentinel ---
        /// Must be the last enumerator; defines the number of distinct flag types.
        COUNT
    };

    // ============================================================================
    //  PointClass — what kind of grid point is this?
    // ============================================================================

    enum class PointClass : uint8_t
    {
        /// Owned by this rank — participates in collision.
        InteriorPhysical = 0,

        /// MPI communication ghost layer — data received from a neighbour rank
        /// via halo_end.  Not in IndexLists.
        MpiHaloCell = 1,

        /// 物理面包络：落在物理域之外、没有任何 rank 会发送它。这一面是本块
        /// 的物理边界，据此选择壁面闭合，而不是把它当成待填充的垃圾内存。
        PhysicalEnvelope = 2,
    };

    // ============================================================================
    //  编译期能力标志
    // ============================================================================

    enum class SgsVariant : int
    {
        None = 0,
        Smagorinsky = 1,
        Wale = 2,
    };

    enum class ForceVariant : int
    {
        None = 0,
        Guo = 1,
        VelocityShift = 2,
        // --- 标量源项 ---
        ChemicalPotential = 10,
    };

    enum class ForceMode
    {
        VelocityShift,
        SourceTerm,
    };

    enum class InitRegion
    {
        All,
        Fluid
    };

    /**
     * @brief Kind of storage a model block needs.
     */
    enum class BlockKind : std::uint8_t
    {
        Fluid,
        Scalar
    };

    /// Why the step loop should stop.  The driver owns this decision so every
    /// representation terminates through the same contract.
    enum class StopReason
    {
        None,
        Diverged,
        Converged
    };

    /// Terminal state of one run.  The driver's StepOutcome is the only place
    /// that decides a terminal state; the facade, the run manifest and the CLI
    /// exit code all derive from it instead of re-deriving success from "no
    /// exception was thrown".
    enum class RunStatus : std::uint8_t
    {
        /// Reached the requested step count without a stop condition.
        Completed,
        /// A convergence monitor declared the run converged.
        Converged,
        /// The solution left the stable range or became non-finite.
        Diverged,
        /// A step was refused at its commit point (stability check or rollback)
        /// without a divergence verdict.
        StepRejected,
        /// A device kernel launch or device runtime call failed.
        DeviceError,
        /// Output, checkpoint or manifest I/O failed.
        IoError,
        /// The case configuration or an argument was rejected before running.
        InvalidInput,
        /// The run stopped because the caller asked it to stop.
        Cancelled,
    };

    /// Stable display name for a terminal run state.
    inline const char *to_string(RunStatus status)
    {
        switch (status)
        {
        case RunStatus::Completed:
            return "Completed";
        case RunStatus::Converged:
            return "Converged";
        case RunStatus::Diverged:
            return "Diverged";
        case RunStatus::StepRejected:
            return "StepRejected";
        case RunStatus::DeviceError:
            return "DeviceError";
        case RunStatus::IoError:
            return "IoError";
        case RunStatus::InvalidInput:
            return "InvalidInput";
        case RunStatus::Cancelled:
            return "Cancelled";
        }
        return "Unknown";
    }

    // =============================================================================
    //  Sweep assembly phases (compile-time registration + timing buckets)
    // =============================================================================

    /**
     * @brief Phase bucket a sweep is registered into at compile time.
     *
     * It is also the timing bucket the performance registry accumulates into:
     * registering a sweep and attributing its time go through the same enum,
     * so the phase breakdown is representation-neutral.  A scheme maps each
     * value onto the stage that runs its sweeps and may reject values it does
     * not use (the moment scheme has no inner/outer collision split).
     */
    enum class SweepPhase : std::uint8_t
    {
        PreCollision,
        Boundary,
        InnerCollision,
        InteriorStream,
        OuterCollision,
        PostCollision,
        COUNT
    };

    /// Stable display name for a sweep phase bucket.
    inline const char *to_string(SweepPhase phase)
    {
        switch (phase)
        {
        case SweepPhase::PreCollision:
            return "PreCollision";
        case SweepPhase::Boundary:
            return "Boundary";
        case SweepPhase::InnerCollision:
            return "InnerCollision";
        case SweepPhase::InteriorStream:
            return "InteriorStream";
        case SweepPhase::OuterCollision:
            return "OuterCollision";
        case SweepPhase::PostCollision:
            return "PostCollision";
        case SweepPhase::COUNT:
            break;
        }
        return "Unknown";
    }

} // namespace opencal
