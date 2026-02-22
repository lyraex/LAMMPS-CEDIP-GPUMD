# LAMMPS GPU Parallelization Analysis for GPUMD Integration

## Project Goal
Apply LAMMPS multi-GPU parallelization methods to the GPUMD (GPU Molecular Dynamics) package.

## LAMMPS GPU Architecture Overview

### GPU API Support
LAMMPS uses **Geryon** - a unified abstraction layer supporting:
- **CUDA** (NVIDIA GPUs)
- **HIP** (AMD GPUs via ROCm)
- **OpenCL** (cross-platform: Intel, NVIDIA, AMD, Apple)

Location: `/lib/gpu/geryon/` with headers like `nvd_*.h`, `hip_*.h`, `ocl_*.h`, `ucl_*.h`

## Multi-GPU Parallelization Strategy

### 1. MPI-Based GPU Assignment
**File:** `lib/gpu/lal_device.cpp` (lines 70-256)

**Hierarchy:**
```
MPI World Communicator
  ↓
Per-Node Communicators (MPI_Comm_split by node)
  ↓
Per-GPU Communicators (_comm_gpu)
  ↓
Individual GPU Assignment
```

**Key Features:**
- Multiple MPI ranks can share the same GPU (via CUDA MPS for NVIDIA)
- Node-aware assignment: `_procs_per_gpu = ceil(procs_per_node / ndevices)`
- Selection based on: compute capability, device type, user specification
- Creates per-GPU MPI communicator for synchronization

### 2. Dynamic Host-GPU Load Balancing
**File:** `lib/gpu/lal_balance.h`

**Balance Class:**
- `_particle_split` - fraction of particles on GPU (default target: 90%)
- Dynamic adjustment: measured every 25 timesteps or first 10 steps
- Compares GPU vs CPU execution time
- Adjusts split ratio with gap factor (1.10) to balance workload

**Three GPU Modes:**
- `GPU_FORCE` - GPU computes forces on GPU neighbor lists
- `GPU_NEIGH` - GPU builds neighbor lists and computes forces
- `GPU_HYB_NEIGH` - Hybrid: CPU builds neighbor lists, GPU computes forces

### 3. Work Distribution Across Multiple GPUs

**Domain Decomposition:**
- Each MPI rank assigned to a GPU based on node topology
- Work distributed via MPI spatial partitioning
- Each GPU processes its local domain of atoms
- MPI handles boundary communication between domains

**Load Balancing Sync:**
```cpp
MPI_Allreduce(&gpu_time, &max_gpu_time, 1, MPI_DOUBLE, MPI_MAX,
              _device->gpu_comm());
```
- Synchronizes GPU execution times across processes sharing device
- Determines bottleneck GPU for balancing decisions
- All-reduce averaged across replica communicator

## Key Components

### Device Management
**Files:** `lib/gpu/lal_device.h/.cpp`

**Device Class Template Manages:**
- UCL_Device GPU abstraction
- Atom storage and copying
- Answer (force/energy) accumulation
- Neighbor list data
- Command queues/streams for async execution
- MPI communicators for multi-GPU coordination

**Critical Functions:**
- `init_device()` - Device selection and initialization
- `gpu_barrier()` - MPI_Barrier on per-GPU communicator
- `world_barrier()` - MPI_Barrier on world communicator

### Atom Data
**Files:** `lib/gpu/lal_atom.h/.cpp`

- Position, velocity, type, charge storage on GPU
- Memory allocated with 10% padding for dynamic sizing
- Mixed precision support: single for positions, double for forces (default)

### Answer Accumulation
**Files:** `lib/gpu/lal_answer.h/.cpp`

**Result Flow:**
1. GPU kernels accumulate forces/torques in shared memory
2. Thread blocks store results to global memory
3. Async data copy back to host
4. Results added to LAMMPS arrays via `get_answers()`

Queue-based processing: `std::queue<Answer<numtyp,acctyp> *> ans_queue;`

### Neighbor Lists
**Files:** `lib/gpu/lal_neighbor.h/.cpp`

- GPU-accelerated bin construction
- Cell-based neighbor pairing
- Packed format for coalesced memory access
- Optional prefetching of neighbor indices

## Kernel Architecture

### Typical Kernel Pattern
**Example:** `lib/gpu/lal_beck.cu`

```cuda
__kernel void k_force(
  const __global numtyp4 *restrict x_,     // positions
  const __global numtyp4 *restrict params, // parameters
  const __global int *dev_nbor,            // neighbor info
  __global acctyp3 *restrict ans,          // force output
  __global acctyp *restrict engv,          // energy/virial output
  const int eflag, const int vflag,        // compute flags
  const int inum, const int nbor_pitch, const int t_per_atom
)
```

**Parallelization:**
- Thread-per-atom or multiple threads-per-atom (typically 4 threads/atom)
- Shared memory for frequently accessed parameters
- Coalesced global memory access
- Texture caching for position reads (CUDA/HIP)
- Warp-level shuffles for reductions

## Synchronization Mechanisms

### Intra-GPU
**File:** `lib/gpu/lal_pre_cuda_hip.h`

- Thread block: `__syncthreads()`
- Warp-level: `__syncwarp()`, `shfl_down()`, `shfl_xor()`
- Device-level: `cudaStreamSynchronize()` via Geryon `ucl_sync()`

### Inter-GPU
**File:** `lib/gpu/lal_device.h` (lines 208-220)

```cpp
inline void world_barrier() { MPI_Barrier(_comm_world); }
inline void gpu_barrier() { MPI_Barrier(_comm_gpu); }
```

Used in balance measurements and device initialization.

## Performance Optimizations

### Memory Access
- Texture caching for position reads (CUDA/HIP)
- Coalesced global memory writes
- Shared memory for frequently accessed parameters
- 10% memory padding for dynamic resizing

### Computation
- Multiple threads per atom reduces atomic operations
- Shared memory reduction for energy/virial
- Fast math operations (native transcendentals)
- Shuffle operations for warp-level communication

### Multi-GPU Scaling
- Dynamic load balancing between host and GPU
- Configurable particle splitting
- MPI communication overlaps with GPU computation
- CUDA MPS for concurrent kernel execution from multiple processes

## Configuration

### Device Configuration
**Files:** `lib/gpu/lal_preprocessor.h`, `lib/gpu/lal_pre_cuda_hip.h`

**Per-Architecture Tuning:**
```
CUDA/NVIDIA (CONFIG_ID 100-199):
  - SIMD_SIZE: 32 (warp)
  - BLOCK_PAIR: 256 threads
  - THREADS_PER_ATOM: 4
  - MAX_SHARED_TYPES: 11

HIP/AMD (CONFIG_ID 300-399):
  - SIMD_SIZE: 64 (wavefront)
  - Same block/thread configuration

OpenCL (CONFIG_ID 200-299, 400-499, 500-599):
  - Runtime configuration (string-based)
  - Device-specific compilation
```

### Precision Modes
- `-D_SINGLE_SINGLE` - Single precision throughout
- `-D_SINGLE_DOUBLE` - Mixed: single positions, double forces (default)
- `-D_DOUBLE_DOUBLE` - Full double precision

## Code Organization

### GPU Library (`/lib/gpu/`)
Pre-compiled accelerated kernels:
- 100+ pair force kernels: `lal_*.cu` (device code), `lal_*_ext.cpp` (host interface)
- Core infrastructure: `lal_device`, `lal_atom`, `lal_answer`, `lal_neighbor`, `lal_balance`
- Build files: `Makefile.cuda`, `Makefile.hip`, `Makefile.linux_opencl`

### LAMMPS Integration (`/src/GPU/`)
- Pair style wrappers: `pair_*_gpu.cpp/.h`
- Fix GPU: `fix_gpu.cpp/.h` - main integration point
- Thermostats/barostats: `fix_nve_gpu.cpp`, `fix_nh_gpu.cpp`
- K-space solver: GPU-accelerated PPPM

### Geryon Abstraction (`/lib/gpu/geryon/`)
Unified API across CUDA/HIP/OpenCL (include-only headers)

## Key Files Summary

| File | Purpose | Lines of Interest |
|------|---------|-------------------|
| `lib/gpu/lal_device.h/.cpp` | Device init, MPI setup, multi-GPU management | 70-256 (GPU assignment) |
| `lib/gpu/lal_balance.h` | Host-GPU load balancing | 174-175 (MPI sync) |
| `lib/gpu/lal_atom.h/.cpp` | GPU atom data structures | - |
| `lib/gpu/lal_answer.h/.cpp` | Force/energy result accumulation | - |
| `lib/gpu/lal_neighbor.h/.cpp` | GPU neighbor list construction | - |
| `lib/gpu/lal_*.cu` | Device kernels (100+ pair potentials) | - |
| `lib/gpu/lal_*_ext.cpp` | Host-GPU interface for each potential | - |
| `src/GPU/fix_gpu.cpp/.h` | LAMMPS integration point | - |
| `lib/gpu/geryon/*.h` | GPU API abstraction layer | - |
| `lib/gpu/lal_preprocessor.h` | Architecture-specific config | - |
| `lib/gpu/lal_pre_cuda_hip.h` | CUDA/HIP sync primitives | - |

## Applicability to GPUMD

### Key Concepts to Adapt:
1. **MPI-based GPU assignment** with node-aware topology
2. **Per-GPU communicators** for synchronization among processes sharing a device
3. **Dynamic load balancing** between CPU and GPU
4. **Particle splitting** mechanism for host-GPU work distribution
5. **Asynchronous execution** and communication overlap
6. **Multi-API abstraction** via Geryon-style framework

### Implementation Strategy:
- Study MPI communicator setup in `lal_device.cpp:70-256`
- Adapt Balance class logic from `lal_balance.h` for dynamic load balancing
- Consider Geryon abstraction for cross-platform GPU support
- Implement per-GPU MPI barriers and timing synchronization
- Design particle splitting mechanism for GPUMD's force computation

### Next Steps:
1. Examine GPUMD's current GPU implementation
2. Identify integration points for multi-GPU support
3. Design MPI communicator hierarchy for GPUMD
4. Prototype load balancing mechanism
5. Implement cross-GPU synchronization
