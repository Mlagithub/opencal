"""Check layer direction and geometry migration invariants.

Run from anywhere: py -3 tools/check_layer_dependencies.py
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / "include" / "OpenCAL"
SRC = ROOT / "src"
SCANNED_SUFFIXES = {".hpp", ".cpp", ".h", ".cu", ".cuh", ".inl"}

# Allowed dependency direction per layer.  io/logger.hpp is treated as a
# cross-cutting utility by the layers whose existing diagnostics depend on it.
LAYER_ALLOWED = {
    "core": {"core"},
    "domain": {"core", "domain"},
    "communication": {"core", "domain", "communication", "io"},
    "preprocessing": {"core", "domain", "preprocessing", "io"},
    "representation": {"core", "domain", "representation", "interfaces"},
    "interfaces": {"core", "domain", "interfaces"},
    "dynamics": {
        "core", "domain", "dynamics", "representation", "interfaces", "io",
    },
    "boundaries": {
        "core", "domain", "boundaries", "preprocessing", "representation",
        "dynamics", "interfaces", "io",
    },
    "backend": {
        "core", "domain", "backend", "boundaries", "communication", "dynamics",
        "interfaces", "io", "representation",
    },
    "scheme": {
        "core", "domain", "scheme", "representation", "dynamics", "boundaries",
        "interfaces", "io", "backend",
    },
    "io": {"core", "domain", "io", "representation"},
    "decomposition": {"core", "domain", "decomposition", "io"},
    # Assembly data contracts (SimulationAssembly, Driver, ModelDefinition,
    # material/coupling specs) live below physics, initialization, observers
    # and pipeline so those layers never have to include pipeline/ back.
    "assembly": {
        "core", "domain", "communication", "representation", "interfaces",
        "dynamics", "io", "backend", "assembly",
    },
    "physics": {
        "core", "domain", "dynamics", "initialization", "io", "physics",
        "scheme", "assembly",
    },
    "initialization": {"core", "interfaces", "initialization", "assembly"},
    "observers": {
        "core", "domain", "observers", "communication", "interfaces", "io",
        "assembly",
    },
    "pipeline": {
        "core", "domain", "communication", "preprocessing", "representation",
        "boundaries", "dynamics", "interfaces", "io", "physics",
        "initialization", "scheme", "observers", "backend", "decomposition",
        "assembly", "pipeline",
    },
}

# Cross-layer includes that are still accepted.  The table is empty: no
# historical exception remains, and any new edge must be fixed by moving the
# shared interface or the representation adapter rather than whitelisting it.
LEGACY_EXCEPTIONS = {}

# Migration list for the remaining thin adapters.  The gate rejects any new
# file that relies on these legacy tokens; existing files are reported only as
# an explicit inventory and must shrink as call sites migrate to geometry.
MIGRATION_INVENTORY = {
    "include/OpenCAL/observers/block_sampling.hpp": "single-block whole-domain sample target without block state",
}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def included_headers(path: Path):
    text = read(path)
    for match in re.finditer(r'#include\s*[<"]([^>"]+)[>"]', text):
        yield match.group(1)


def opencal_layer(header: str) -> str:
    if not header.startswith("OpenCAL/"):
        return ""
    parts = header.split("/")
    return parts[1] if len(parts) > 1 else ""


def source_layer(path: Path) -> str:
    if path.is_relative_to(INCLUDE):
        return path.relative_to(INCLUDE).parts[0]
    if path.is_relative_to(SRC):
        return path.relative_to(SRC).parts[0]
    return ""


def checked_files():
    for base in (INCLUDE, SRC):
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in SCANNED_SUFFIXES:
                yield path


def check_acyclic(errors):
    """The layer graph itself must be a strict DAG.

    ``LAYER_ALLOWED`` is the declared dependency order; a cycle in it means a
    new reverse edge slipped back in through a whitelist entry.  Check the
    graph rather than only the individual includes so the order stays strict
    even when no current file exercises the edge yet.
    """
    known = set(LAYER_ALLOWED)
    edges = {
        layer: sorted(target for target in targets if target in known and target != layer)
        for layer, targets in LAYER_ALLOWED.items()
    }
    state = {}  # 0 = visiting, 1 = done
    stack = []

    def visit(node):
        state[node] = 0
        stack.append(node)
        for nxt in edges.get(node, ()):
            if state.get(nxt) == 0:
                cycle = stack[stack.index(nxt):] + [nxt]
                errors.append("layer dependency cycle: " + " -> ".join(cycle))
                return True
            if nxt not in state and visit(nxt):
                return True
        stack.pop()
        state[node] = 1
        return False

    for layer in sorted(edges):
        if layer not in state and visit(layer):
            return


def check_layers(errors):
    for path in checked_files():
        layer = source_layer(path)
        if layer not in LAYER_ALLOWED:
            continue
        allowed = LAYER_ALLOWED[layer]
        rel = path.relative_to(ROOT).as_posix()
        exceptions = LEGACY_EXCEPTIONS.get(rel, set())
        for header in included_headers(path):
            target_layer = opencal_layer(header)
            if (not target_layer or target_layer in allowed or target_layer == "config"
                    or header in exceptions):
                continue
            # io/logger.hpp is the only cross-cutting header accepted by the
            # communication layer; other io headers must stay out.
            if layer == "communication" and header == "OpenCAL/io/logger.hpp":
                continue
            errors.append(
                f"{rel} includes {header} outside layers {sorted(allowed)}"
            )


def check_domain_and_core(errors):
    for path in checked_files():
        layer = source_layer(path)
        if layer == "domain":
            for header in included_headers(path):
                target = opencal_layer(header)
                if target and target != "domain" and target != "core" and target != "config":
                    errors.append(
                        f"{path.relative_to(ROOT)} includes {header} outside the domain layer"
                    )
        if layer == "core":
            rel = path.relative_to(ROOT).as_posix()
            exceptions = LEGACY_EXCEPTIONS.get(rel, set())
            for header in included_headers(path):
                target = opencal_layer(header)
                if (target and target != "core" and header not in exceptions
                        and target != "config"
                        and header != "OpenCAL/io/logger.hpp"):
                    errors.append(
                        f"{rel} includes {header} from a non-core layer"
                    )


def check_legacy_tokens(errors):
    banned = re.compile(
        r"\b(GlobalExtent|BlockLayout|GlobalCoord|LocalCoord|target_global_coords|"
        r"sample_index_at|global_dims|index_to_coord|coord_to_index|local_to_global|"
        r"local_to_global_wrapped|global_to_local|global_bounds|wrap_coord|"
        r"global_index|coord_to_parent|coord_to_child_range)\b"
    )
    legacy_header = re.compile(r"moment_block_geometry\.hpp")
    for path in list(checked_files()) + list((ROOT / "tests").rglob("*")):
        if path.suffix not in SCANNED_SUFFIXES:
            continue
        text = read(path)
        rel = path.relative_to(ROOT).as_posix()
        for token in banned.findall(text):
            errors.append(f"{rel} still references {token}")
        if legacy_header.search(text):
            errors.append(f"{rel} still includes moment_block_geometry.hpp")

    neighbor_users = re.compile(r"neighbor_static\s*<")
    for path in checked_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel in MIGRATION_INVENTORY:
            continue
        if neighbor_users.search(read(path)):
            errors.append(
                f"{rel} calls neighbor_static without a migration inventory entry"
            )


def check_geometry_types_and_namespaces(errors):
    geometry_headers = {
        "core/lattice_index.hpp": "opencal::core",
        "core/face_direction.hpp": "opencal::core",
        "domain/block_id.hpp": "opencal::domain",
        "domain/grid_geometry.hpp": "opencal::domain",
        "domain/block_geometry.hpp": "opencal::domain",
        "domain/decomposition_topology.hpp": "opencal::domain",
    }
    for rel, namespace in geometry_headers.items():
        path = INCLUDE / rel
        if not path.exists():
            errors.append(f"missing geometry header: {rel}")
            continue
        text = read(path)
        if f"namespace {namespace}" not in text:
            errors.append(f"{rel} is not declared in namespace {namespace}")

    face_header = INCLUDE / "core" / "face_direction.hpp"
    if face_header.exists():
        face_text = read(face_header)
        if "enum class FaceDirection" not in face_text:
            errors.append("face_direction.hpp is missing FaceDirection")
    block_id_header = INCLUDE / "domain" / "block_id.hpp"
    if block_id_header.exists() and "BlockId" not in read(block_id_header):
        errors.append("block_id.hpp is missing BlockId")

    halo_codec = INCLUDE / "communication" / "halo_tag_codec.hpp"
    if halo_codec.exists():
        halo_text = read(halo_codec)
        if "BlockId" not in halo_text:
            errors.append("halo_tag_codec.hpp must use domain::BlockId")
        if "face_bits" not in halo_text:
            errors.append("halo_tag_codec.hpp must normalize face directions to face_bits")

    # Geometry-bearing representation headers must not masquerade as core.
    # The interface layer intentionally declares its contracts in opencal::core.
    namespace_core = re.compile(r"namespace\s+opencal::core\b")
    exceptions = LEGACY_EXCEPTIONS
    for path in (INCLUDE / "representation").rglob("*.hpp"):
        rel = path.relative_to(ROOT).as_posix()
        if namespace_core.search(read(path)) and rel not in exceptions:
            errors.append(
                f"{rel} declares opencal::core outside the core layer"
            )

    # Observers must not compute face roles from raw axis/side pairs.
    face_pair = re.compile(r"\b(?:face_role|face_index)\s*\([^)]*,")
    for path in (INCLUDE / "observers").rglob("*"):
        if path.suffix in SCANNED_SUFFIXES and face_pair.search(read(path)):
            errors.append(
                f"{path.relative_to(ROOT)} derives a face role from raw axis/side"
            )
    for path in (SRC / "observers").rglob("*"):
        if path.suffix in SCANNED_SUFFIXES and face_pair.search(read(path)):
            errors.append(
                f"{path.relative_to(ROOT)} derives a face role from raw axis/side"
            )


def check_specific_invariants(errors):
    grid_geometry = INCLUDE / "domain" / "grid_geometry.hpp"
    grid_text = read(grid_geometry)
    for helper in ("core::lattice_coords_from_flat", "core::lattice_flat_index",
                   "core::periodic_wrap"):
        if helper not in grid_text:
            errors.append(f"grid_geometry.hpp does not delegate to {helper}")

    for name, path in (
        ("moment_block_projector.hpp",
         INCLUDE / "pipeline" / "moment" / "moment_block_projector.hpp"),
        ("moment_block_projector.cpp",
         SRC / "pipeline" / "moment" / "moment_block_projector.cpp"),
    ):
        if not path.exists():
            errors.append(f"missing projector file: {name}")
            continue
        text = read(path)
        if "BlockLayout" in text or "GlobalExtent" in text:
            errors.append(f"{name} still uses legacy layout types")

    block_sampling = INCLUDE / "observers" / "block_sampling.hpp"
    sampling_text = read(block_sampling)
    if "class SamplingView" not in sampling_text:
        errors.append("block_sampling.hpp is missing SamplingView")
    for token in ("target_global_coords", "sample_index_at", "global_dims"):
        if re.search(rf"\b{token}\b", sampling_text):
            errors.append(f"block_sampling.hpp still declares {token}")
    if "#include <OpenCAL/preprocessing/" in sampling_text:
        errors.append("block_sampling.hpp must not include preprocessing headers")

    probe_geometry = INCLUDE / "observers" / "probe_geometry.hpp"
    if probe_geometry.exists():
        probe_text = read(probe_geometry)
        if "grid_dims(" in probe_text or "coord_to_index(" in probe_text:
            errors.append("probe_geometry.hpp still contains local coordinate helpers")
    for path in (SRC / "observers").rglob("*"):
        if path.suffix not in SCANNED_SUFFIXES:
            continue
        text = read(path)
        for token in ("target_global_coords", "sample_index_at", "global_dims("):
            if token in text:
                errors.append(
                    f"{path.relative_to(ROOT)} still calls {token}"
                )

    halo_header = INCLUDE / "pipeline" / "moment" / "moment_halo_exchange.hpp"
    halo_text = read(halo_header)
    for method in ("validate_blocks", "plan_cross_rank_messages",
                   "plan_local_copies"):
        if method not in halo_text:
            errors.append(f"moment_halo_exchange.hpp is missing {method}")

    halo_direction = INCLUDE / "pipeline" / "moment" / "moment_halo_exchange.hpp"
    if halo_direction.exists() and "neighbor" not in read(halo_direction):
        errors.append("moment_halo_exchange.hpp is missing neighbor direction checks")


def main() -> int:
    errors = []
    check_acyclic(errors)
    check_layers(errors)
    check_domain_and_core(errors)
    check_legacy_tokens(errors)
    check_geometry_types_and_namespaces(errors)
    check_specific_invariants(errors)

    if errors:
        for error in errors:
            print(f"[layer-check] {error}", file=sys.stderr)
        return 1
    print("layer dependency check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
