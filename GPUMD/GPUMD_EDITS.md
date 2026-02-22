# GPUMD Source Code Modifications

## Overview

Four files were modified to add native cylindrical box geometry support, intended for PKA (Primary Knock-on Atom) radiation damage cascade simulations. The cylinder is aligned along the z-axis (periodic), with non-periodic x/y boundaries. Atoms outside the cylinder are removed at initialization, and radial groups are auto-assigned for boundary management.

---

## 1. `src/model/box.cuh`

**Purpose:** Added cylindrical geometry parameters and helper method declarations to the `Box` class.

**Changes:** Added the following public members and method declarations inside the `Box` class body:

```cpp
// Cylindrical geometry support
bool is_cylindrical = false;        // true if using cylindrical box
double cyl_radius = 0.0;            // cylinder radius (Angstroms)
double cyl_length = 0.0;            // cylinder length (Angstroms)
double cyl_center_x = 0.0;          // cylinder axis center x-coordinate
double cyl_center_y = 0.0;          // cylinder axis center y-coordinate
double cyl_thickness_frozen = 5.0;  // thickness of frozen boundary layer
double cyl_thickness_thermo = 5.0;  // thickness of thermostat layer

// Cylinder helper methods
double get_radial_distance(double x, double y) const;
int get_cylinder_group(double x, double y) const;
bool is_inside_cylinder(double x, double y) const;
```

---

## 2. `src/model/box.cu`

**Purpose:** Implemented the three cylinder helper methods declared in `box.cuh`.

**Changes:** Three methods appended at the end of the file:

### `get_radial_distance(x, y)`
Returns the radial distance of a point from the cylinder axis:
```cpp
double Box::get_radial_distance(double x, double y) const
{
  double dx = x - cyl_center_x;
  double dy = y - cyl_center_y;
  return sqrt(dx * dx + dy * dy);
}
```

### `get_cylinder_group(x, y)`
Returns the auto-assigned group index (0–3) based on radial distance. The thermostat layer is split into two equal-width sub-groups (1 and 2) because `heat_nhc` requires distinct source and sink groups:

```
Group 0: r > R_freeze                        (frozen, outermost)
Group 1: R_freeze - thermo/2 < r < R_freeze  (outer thermostat, heat_nhc source)
Group 2: R_freeze - thermo   < r < R_freeze - thermo/2  (inner thermostat, heat_nhc sink)
Group 3: r < R_freeze - thermo               (NVE bulk, innermost)
```

where `R_freeze = cyl_radius - cyl_thickness_frozen`.

### `is_inside_cylinder(x, y)`
Returns `true` if the point is within the cylinder radius. Returns `true` unconditionally if `is_cylindrical = false` (backward compatible).

---

## 3. `src/model/read_xyz.cu`

**Purpose:** Parse the `cylinder=` keyword from model.xyz line 2, filter atoms to the cylinder interior, and auto-assign radial groups.

**Changes:** Two blocks added to the existing `read_xyz()` / `read_xyz_line_2()` functions.

### Block 1 — Parsing (inside `read_xyz_line_2()`, after lattice parsing)

Scans tokens on line 2 of model.xyz for `cylinder="..."` and parses:
- Required: `radius <value>` and `length <value>`
- Optional: `thickness_frozen <value>`, `thickness_thermo <value>`, `center_x <value>`, `center_y <value>`
- Defaults: `center_x = box_x/2`, `center_y = box_y/2`, frozen = 5.0 Å, thermo = 5.0 Å
- Forces `box.pbc_x = 0` and `box.pbc_y = 0`
- Prints a summary of the geometry and group boundaries

**Syntax in model.xyz line 2:**
```
cylinder="radius 50.0 length 200.0 thickness_frozen 3.567 thickness_thermo 5.0"
```

### Block 2 — Atom filtering and group assignment (after `input.close()`)

If `box.is_cylindrical` is set, this block:
1. Iterates over all atoms read from file
2. Keeps only atoms where `box.is_inside_cylinder(x, y)` is true
3. Reformats position and velocity arrays to GPUMD's SoA layout for the reduced atom count
4. Sets `atom.number_of_atoms = N_inside`
5. Creates grouping method 0 with 4 groups using `box.get_cylinder_group(x, y)` per atom
6. Prints atom counts per group

**Note on velocity handling:** Velocities read from model.xyz are preserved through the filter. It is strongly recommended to include velocities in model.xyz (using `properties=species:S:1:pos:R:3:vel:R:3` with a Maxwell-Boltzmann distribution at the target temperature) rather than relying on the `velocity` command in run.in, to ensure correct temperature initialization after filtering.

---

## 4. `src/integrate/ensemble_nhc.cu`

**Purpose:** Fix `dump_thermo` reporting all zeros when using `heat_nhc`.

**Root cause:** `Ensemble_NHC::compute2()` dispatches to either `integrate_nvt_nhc_2()` (for NVT, `type == 2`) or `integrate_heat_nhc_2()` (for NEMD heat flux, `type != 2`). The NVT branch calls `find_thermo()` which populates the `gpu_thermo` vector that `dump_thermo` reads. The `heat_nhc` branch did not call `find_thermo()`, leaving `gpu_thermo` all-zero.

**Change:** Added a `find_thermo()` call at the end of the `heat_nhc` branch in `compute2()`:

```cpp
} else {
    integrate_heat_nhc_2(
      time_step, group, atom.mass, atom.force_per_atom,
      atom.position_per_atom, atom.velocity_per_atom);
    // Populate gpu_thermo so dump_thermo reports correct T, KE, PE, virial
    find_thermo(
      false, box.get_volume(), group, atom.mass,
      atom.potential_per_atom, atom.velocity_per_atom,
      atom.virial_per_atom, thermo);
}
```

**Effect:** `thermo.out` now correctly reports system temperature, kinetic energy, potential energy, and pressure components when using `heat_nhc`.

---

## Usage Summary

### model.xyz line 2 format
```
pbc="F F T" lattice="Lx 0 0  0 Ly 0  0 0 Lz" cylinder="radius R length Lz thickness_frozen Tf thickness_thermo Tt" properties=species:S:1:pos:R:3:vel:R:3
```
- `Lx`, `Ly` ≥ 2R (bounding box; atoms outside cylinder are removed)
- `pbc="F F T"` is overridden internally to enforce non-periodic x/y

### run.in for cascade simulation
```
potential nep.txt z        # z-partition for multi-GPU

fix 0                      # freeze group 0 (outermost layer)
ensemble heat_nhc 300 100 0.01 1 2  # thermostat groups 1+2; group 3 = NVE
time_step 1

dump_thermo 100
dump_exyz 100 1 0 0 1
compute 0 10 100 temperature   # per-group temperatures

run 50000
```

### Group layout
| Group | Region | Role | Atoms (example, R=50Å, Tf=3.567Å, Tt=5Å) |
|-------|--------|------|------------------------------------------|
| 0 | r > 46.43 Å | Frozen (`fix 0`) | 38,988 |
| 1 | 43.93–46.43 Å | `heat_nhc` source (~300.01 K) | 25,536 |
| 2 | 41.43–43.93 Å | `heat_nhc` sink (~299.99 K) | 23,940 |
| 3 | r < 41.43 Å | NVE bulk (cascade zone) | 193,173 |
