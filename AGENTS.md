# AGENTS.md

Guidelines for agents working on this repository.

## Engineering Rules

- **Keep changes small and direct**: Touch the narrowest set of files required. Avoid speculative abstractions, boilerplate wrappers, or unrequested refactors.
- **Delete obsolete code aggressively**: Remove dead paths, unused flags, legacy compatibility layers, and stale build artifacts instead of maintaining parallel implementations.
- **Respect layer boundaries**:
  - `csrc/`: Performance-critical CUDA kernels, model components, and static recipes. No HTTP, UI, or application state.
  - `src/`: Rust CLI, HTTP/SSE serving, recipe registry, and `cxx` bindings. Always use `cxx` for Rust↔C++ FFI; never hand-write raw C ABI glue.
  - `web/`: Schema-driven frontend. Never hardcode individual recipe request structs or field lists in shared server or frontend code; drive forms and validation from recipe-declared schemas.
- **Single-binary & offline runtime**: Do not add unnecessary dependencies or outbound network calls in the runtime binary. Build-time cached asset downloads are acceptable when explicitly configured and cleanly cached across incremental builds.
- **Safety & lifecycle**:
  - Validate and contain all user-supplied paths (model paths, output filenames, static routes) against directory traversal.
  - Support cooperative cancellation across long-running GPU loops so in-flight cancel, recipe switching, SSE disconnect, and `SIGINT` unwind cleanly and release VRAM without corrupting CUDA state.
- **Clean git hygiene**: Keep generated artifacts, caches, model weights, profiles, and media outputs out of version control. Make focused, logical commits.

## Profiling & Optimization Rules

- **Measure before and after**: Never optimize on guesswork. Capture baselines and post-change profiles with `nsys` (end-to-end timeline, host gaps, launch overhead, memory transfers) and `ncu` (kernel compute/memory SOL, warp stalls, occupancy, register spills).
- **Target real bottlenecks first**:
  - Eliminate host launch gaps and redundant synchronizations (prefer static CUDA Graphs on steady-state loops).
  - Fuse memory-bound elementwise, normalization, quantization, and epilogue operations to avoid extra global memory round-trips.
  - Keep Tensor Core inner loops spill-free (`0` local memory spills) and memory accesses coalesced/vectorized.
  - Minimize peak VRAM and avoid unnecessary CPU↔GPU transfers or temporary full-size allocations.
- **Guard accuracy alongside speed**: Quantization, fusion, and layout changes must preserve output quality. Compare numerical error (SNR / relative L2) and visual outputs against a reference before accepting a speedup; never silently trade away quality.
- **Report real numbers**: Record exact hardware, resolution, step count, cold vs. warm/resident latency, and per-stage timings when evaluating performance.

## Verification

- Always verify a clean release build after code or asset changes.
- Exercise end-to-end paths affected by your change (CLI, API/SSE streaming, dynamic recipe load/unload, cancellation, and error handling).
- Terminate any temporary background server or test process before finishing so GPU VRAM is released.
