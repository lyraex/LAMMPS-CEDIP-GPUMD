/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with GPUMD.  If not, see <http://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
The class defining the simulation model.
------------------------------------------------------------------------------*/

#include "atom.cuh"
#include "box.cuh"
#include "group.cuh"
#include "read_xyz.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <cstring>

const std::map<std::string, double> MASS_TABLE{
  {"H", 1.0080000000},
  {"He", 4.0026020000},
  {"Li", 6.9400000000},
  {"Be", 9.0121831000},
  {"B", 10.8100000000},
  {"C", 12.0110000000},
  {"N", 14.0070000000},
  {"O", 15.9990000000},
  {"F", 18.9984031630},
  {"Ne", 20.1797000000},
  {"Na", 22.9897692800},
  {"Mg", 24.3050000000},
  {"Al", 26.9815385000},
  {"Si", 28.0850000000},
  {"P", 30.9737619980},
  {"S", 32.0600000000},
  {"Cl", 35.4500000000},
  {"Ar", 39.9480000000},
  {"K", 39.0983000000},
  {"Ca", 40.0780000000},
  {"Sc", 44.9559080000},
  {"Ti", 47.8670000000},
  {"V", 50.9415000000},
  {"Cr", 51.9961000000},
  {"Mn", 54.9380440000},
  {"Fe", 55.8450000000},
  {"Co", 58.9331940000},
  {"Ni", 58.6934000000},
  {"Cu", 63.5460000000},
  {"Zn", 65.3800000000},
  {"Ga", 69.7230000000},
  {"Ge", 72.6300000000},
  {"As", 74.9215950000},
  {"Se", 78.9710000000},
  {"Br", 79.9040000000},
  {"Kr", 83.7980000000},
  {"Rb", 85.4678000000},
  {"Sr", 87.6200000000},
  {"Y", 88.9058400000},
  {"Zr", 91.2240000000},
  {"Nb", 92.9063700000},
  {"Mo", 95.9500000000},
  {"Tc", 98},
  {"Ru", 101.0700000000},
  {"Rh", 102.9055000000},
  {"Pd", 106.4200000000},
  {"Ag", 107.8682000000},
  {"Cd", 112.4140000000},
  {"In", 114.8180000000},
  {"Sn", 118.7100000000},
  {"Sb", 121.7600000000},
  {"Te", 127.6000000000},
  {"I", 126.9044700000},
  {"Xe", 131.2930000000},
  {"Cs", 132.9054519600},
  {"Ba", 137.3270000000},
  {"La", 138.9054700000},
  {"Ce", 140.1160000000},
  {"Pr", 140.9076600000},
  {"Nd", 144.2420000000},
  {"Pm", 145},
  {"Sm", 150.3600000000},
  {"Eu", 151.9640000000},
  {"Gd", 157.2500000000},
  {"Tb", 158.9253500000},
  {"Dy", 162.5000000000},
  {"Ho", 164.9303300000},
  {"Er", 167.2590000000},
  {"Tm", 168.9342200000},
  {"Yb", 173.0450000000},
  {"Lu", 174.9668000000},
  {"Hf", 178.4900000000},
  {"Ta", 180.9478800000},
  {"W", 183.8400000000},
  {"Re", 186.2070000000},
  {"Os", 190.2300000000},
  {"Ir", 192.2170000000},
  {"Pt", 195.0840000000},
  {"Au", 196.9665690000},
  {"Hg", 200.5920000000},
  {"Tl", 204.3800000000},
  {"Pb", 207.2000000000},
  {"Bi", 208.9804000000},
  {"Po", 210},
  {"At", 210},
  {"Rn", 222},
  {"Fr", 223},
  {"Ra", 226},
  {"Ac", 227},
  {"Th", 232.0377000000},
  {"Pa", 231.0358800000},
  {"U", 238.0289100000},
  {"Np", 237},
  {"Pu", 244},
  {"Am", 243},
  {"Cm", 247},
  {"Bk", 247},
  {"Cf", 251},
  {"Es", 252},
  {"Fm", 257},
  {"Md", 258},
  {"No", 259},
  {"Lr", 262}};

static void read_xyz_line_1(std::ifstream& input, int& N)
{
  std::vector<std::string> tokens = get_tokens(input);
  if (tokens.size() != 1) {
    PRINT_INPUT_ERROR("The first line for the xyz file should have one value.");
  }
  N = get_int_from_token(tokens[0], __FILE__, __LINE__);
  if (N < 2) {
    PRINT_INPUT_ERROR("Number of atoms should >= 2.");
  } else {
    printf("Number of atoms is %d.\n", N);
  }
}

static void read_xyz_line_2(
  std::ifstream& input,
  Box& box,
  int& has_velocity_in_xyz,
  bool& has_mass,
  bool& has_charge,
  int& num_columns,
  int* property_offset,
  std::vector<Group>& group)
{
  std::vector<std::string> tokens = get_tokens_without_unwanted_spaces(input);
  for (auto& token : tokens) {
    std::transform(
      token.begin(), token.end(), token.begin(), [](unsigned char c) { return std::tolower(c); });
  }

  box.pbc_x = box.pbc_y = box.pbc_z = 1; // default is periodic
  for (int n = 0; n < tokens.size(); ++n) {
    const std::string tmp_string = "pbc=";
    if (tokens[n].substr(0, tmp_string.length()) == tmp_string) {
      if (tokens[n].back() == 't') {
        box.pbc_x = 1;
      } else if (tokens[n].back() == 'f') {
        box.pbc_x = 0;
      } else {
        PRINT_INPUT_ERROR("periodic boundary in x direction should be T or F.");
      }
      if (tokens[n + 1] == "t") {
        box.pbc_y = 1;
      } else if (tokens[n + 1] == "f") {
        box.pbc_y = 0;
      } else {
        PRINT_INPUT_ERROR("periodic boundary in y direction should be T or F.");
      }
      if (tokens[n + 2].front() == 't') {
        box.pbc_z = 1;
      } else if (tokens[n + 2].front() == 'f') {
        box.pbc_z = 0;
      } else {
        PRINT_INPUT_ERROR("periodic boundary in z direction should be T or F.");
      }
    }
  }
  printf("Use %s boundary conditions along x.\n", (box.pbc_x == 1) ? "periodic" : "free");
  printf("Use %s boundary conditions along y.\n", (box.pbc_y == 1) ? "periodic" : "free");
  printf("Use %s boundary conditions along z.\n", (box.pbc_z == 1) ? "periodic" : "free");

  // box matrix
  bool has_lattice_in_exyz = false;
  for (int n = 0; n < tokens.size(); ++n) {
    const std::string lattice_string = "lattice=";
    if (tokens[n].substr(0, lattice_string.length()) == lattice_string) {
      has_lattice_in_exyz = true;
      const int transpose_index[9] = {0, 3, 6, 1, 4, 7, 2, 5, 8};
      for (int m = 0; m < 9; ++m) {
        box.cpu_h[transpose_index[m]] = get_double_from_token(
          tokens[n + m].substr(
            (m == 0) ? (lattice_string.length() + 1) : 0,
            (m == 8) ? (tokens[n + m].length() - 1) : tokens[n + m].length()),
          __FILE__,
          __LINE__);
      }
    }
  }
  if (!has_lattice_in_exyz) {
    PRINT_INPUT_ERROR("'lattice' is missing in the second line of the model file.");
  } else {
      printf("Box matrix h = [a, b, c] is\n");
      for (int d1 = 0; d1 < 3; ++d1) {
        for (int d2 = 0; d2 < 3; ++d2) {
          printf("%20.10e", box.cpu_h[d1 * 3 + d2]);
        }
        printf("\n");
      }

      box.get_inverse();

      printf("Inverse box matrix g = inv(h) is\n");
      for (int d1 = 0; d1 < 3; ++d1) {
        for (int d2 = 0; d2 < 3; ++d2) {
          printf("%20.10e", box.cpu_h[9 + d1 * 3 + d2]);
        }
        printf("\n");
      }
  }

  // Parse cylinder geometry if specified
  for (int n = 0; n < tokens.size(); ++n) {
    const std::string cylinder_string = "cylinder=";
    if (tokens[n].substr(0, cylinder_string.length()) == cylinder_string) {
      box.is_cylindrical = true;
      printf("Using cylindrical geometry:\n");

      // Parse cylinder parameters: cylinder="radius X length Y thickness_frozen Z thickness_thermo W"
      // or simpler: cylinder="radius X length Y"
      for (int m = n; m < tokens.size(); ++m) {
        if (tokens[m].find("radius") != std::string::npos) {
          box.cyl_radius = get_double_from_token(tokens[m+1], __FILE__, __LINE__);
          printf("  Cylinder radius: %.2f A\n", box.cyl_radius);
        }
        if (tokens[m].find("length") != std::string::npos) {
          box.cyl_length = get_double_from_token(tokens[m+1], __FILE__, __LINE__);
          printf("  Cylinder length: %.2f A\n", box.cyl_length);
        }
        if (tokens[m].find("thickness_frozen") != std::string::npos) {
          box.cyl_thickness_frozen = get_double_from_token(tokens[m+1], __FILE__, __LINE__);
        }
        if (tokens[m].find("thickness_thermo") != std::string::npos) {
          box.cyl_thickness_thermo = get_double_from_token(tokens[m+1], __FILE__, __LINE__);
        }
        if (tokens[m].find("center_x") != std::string::npos) {
          box.cyl_center_x = get_double_from_token(tokens[m+1], __FILE__, __LINE__);
        }
        if (tokens[m].find("center_y") != std::string::npos) {
          box.cyl_center_y = get_double_from_token(tokens[m+1], __FILE__, __LINE__);
        }
      }

      // Auto-set center if not specified (use box center)
      if (box.cyl_center_x == 0.0 && box.cyl_center_y == 0.0) {
        box.cyl_center_x = box.cpu_h[0] / 2.0;
        box.cyl_center_y = box.cpu_h[4] / 2.0;
      }

      printf("  Cylinder center: (%.2f, %.2f)\n", box.cyl_center_x, box.cyl_center_y);
      printf("  Frozen layer thickness: %.2f A\n", box.cyl_thickness_frozen);
      printf("  Thermostat layer thickness: %.2f A\n", box.cyl_thickness_thermo);

      double R_freeze = box.cyl_radius - box.cyl_thickness_frozen;
      double R_thermo = R_freeze - box.cyl_thickness_thermo;
      double R_thermo_mid = R_freeze - box.cyl_thickness_thermo * 0.5;
      printf("  Group 0 (frozen):          r > %.2f A\n", R_freeze);
      printf("  Group 1 (outer thermostat): %.2f < r < %.2f A (heat_nhc source)\n", R_thermo_mid, R_freeze);
      printf("  Group 2 (inner thermostat): %.2f < r < %.2f A (heat_nhc sink)\n", R_thermo, R_thermo_mid);
      printf("  Group 3 (bulk NVE):         r < %.2f A\n", R_thermo);

      // Force non-periodic in x,y for cylindrical geometry
      if (box.is_cylindrical) {
        box.pbc_x = 0;
        box.pbc_y = 0;
        printf("  Forcing pbc_x = pbc_y = 0 (non-periodic) for cylindrical geometry\n");
      }
    }
  }

  // properties
  const int num_properties = 6;
  std::string property_name[num_properties] = {"species", "pos", "mass", "charge", "vel", "group"};
  int property_position[num_properties] = {
    -1, -1, -1, -1, -1, -1}; // species,pos,mass,charge,vel,group
  for (int n = 0; n < tokens.size(); ++n) {
    const std::string properties_string = "properties=";
    if (tokens[n].substr(0, properties_string.length()) == properties_string) {
      std::string line = tokens[n].substr(properties_string.length(), tokens[n].length());
      for (auto& letter : line) {
        if (letter == ':') {
          letter = ' ';
        }
      }
      std::vector<std::string> sub_tokens = get_tokens(line);
      for (int k = 0; k < sub_tokens.size() / 3; ++k) {
        for (int prop = 0; prop < num_properties; ++prop) {
          if (sub_tokens[k * 3] == property_name[prop]) {
            property_position[prop] = k;
          }
        }
      }

      if (property_position[4] < 0) {
        has_velocity_in_xyz = 0;
        printf("Do not specify initial velocities here.\n");
      } else {
        has_velocity_in_xyz = 1;
        printf("Specify initial velocities here.\n");
      }

      if (property_position[5] < 0) {
        group.resize(0);
        printf("Have no grouping method.\n");
      } else {
        int num_of_grouping_methods =
          get_int_from_token(sub_tokens[property_position[5] * 3 + 2], __FILE__, __LINE__);
        group.resize(num_of_grouping_methods);
        printf("Have %d grouping method(s).\n", num_of_grouping_methods);
      }

      for (int k = 0; k < sub_tokens.size() / 3; ++k) {
        const int tmp_length = get_int_from_token(sub_tokens[k * 3 + 2], __FILE__, __LINE__);
        for (int prop = 0; prop < num_properties; ++prop) {
          if (k < property_position[prop]) {
            property_offset[prop] += tmp_length;
          }
        }
        num_columns += tmp_length;
      }
    }
  }

  if (property_position[0] < 0) {
    PRINT_INPUT_ERROR("'species' or 'properties' is missing in the model file.");
  }
  if (property_position[1] < 0) {
    PRINT_INPUT_ERROR("'pos' or 'properties' is missing in the model file.");
  }
  if (property_position[2] < 0) {
    has_mass = false;
  } else {
    has_mass = true;
  }
  if (property_position[3] < 0) {
    has_charge = false;
  } else {
    has_charge = true;
  }
}

void read_xyz_in_line_3(
  std::ifstream& input,
  const int N,
  const int has_velocity_in_xyz,
  const bool has_mass,
  const bool has_charge,
  const int num_columns,
  const int* property_offset,
  int& number_of_types,
  std::vector<std::string>& atom_symbols,
  std::vector<std::string>& cpu_atom_symbol,
  std::vector<int>& cpu_type,
  std::vector<double>& cpu_mass,
  std::vector<double>& cpu_charge,
  std::vector<double>& cpu_position_per_atom,
  std::vector<double>& cpu_velocity_per_atom,
  std::vector<Group>& group)
{
  cpu_atom_symbol.resize(N);
  cpu_type.resize(N);
  cpu_mass.resize(N);
  cpu_charge.resize(N, 0.0);
  cpu_position_per_atom.resize(N * 3);
  cpu_velocity_per_atom.resize(N * 3);
  number_of_types = atom_symbols.size();

  for (int m = 0; m < group.size(); ++m) {
    group[m].cpu_label.resize(N);
    group[m].number = 0;
  }

  for (int n = 0; n < N; n++) {
    std::vector<std::string> tokens = get_tokens(input);
    if (tokens.size() != num_columns) {
      PRINT_INPUT_ERROR("number of columns does not match properties.\n");
    }

    cpu_atom_symbol[n] = tokens[property_offset[0]];

    bool is_allowed_element = false;
    for (int t = 0; t < number_of_types; ++t) {
      if (cpu_atom_symbol[n] == atom_symbols[t]) {
        cpu_type[n] = t;
        is_allowed_element = true;
      }
    }
    if (!is_allowed_element) {
      PRINT_INPUT_ERROR("There is atom in model.xyz that is not allowed in the used potential.\n");
    }

    for (int d = 0; d < 3; ++d) {
      cpu_position_per_atom[n + N * d] =
        get_double_from_token(tokens[property_offset[1] + d], __FILE__, __LINE__);
    }

    if (has_mass) {
      cpu_mass[n] = get_double_from_token(tokens[property_offset[2]], __FILE__, __LINE__);
      if (cpu_mass[n] <= 0) {
        PRINT_INPUT_ERROR("Atom mass should > 0.");
      }
    } else {
      cpu_mass[n] = MASS_TABLE.at(cpu_atom_symbol[n]);
    }

    if (has_charge) {
      cpu_charge[n] = get_double_from_token(tokens[property_offset[3]], __FILE__, __LINE__);
    }

    if (has_velocity_in_xyz) {
      const double A_per_fs_to_natural = TIME_UNIT_CONVERSION;
      for (int d = 0; d < 3; ++d) {
        cpu_velocity_per_atom[n + N * d] =
          get_double_from_token(tokens[property_offset[4] + d], __FILE__, __LINE__) *
          A_per_fs_to_natural;
      }
    }

    for (int m = 0; m < group.size(); ++m) {
      group[m].cpu_label[n] =
        get_int_from_token(tokens[property_offset[5] + m], __FILE__, __LINE__);
      if (group[m].cpu_label[n] < 0 || group[m].cpu_label[n] >= N) {
        PRINT_INPUT_ERROR("Group label should >= 0 and < N.");
      }
      if ((group[m].cpu_label[n] + 1) > group[m].number) {
        group[m].number = group[m].cpu_label[n] + 1;
      }
    }
  }
}

void find_type_size(
  const int N,
  const int number_of_types,
  const std::vector<int>& cpu_type,
  std::vector<int>& cpu_type_size)
{
  cpu_type_size.resize(number_of_types);

  if (number_of_types == 1) {
    printf("There is only one atom type.\n");
  } else {
    printf("There are %d atom types.\n", number_of_types);
  }

  for (int m = 0; m < number_of_types; m++) {
    cpu_type_size[m] = 0;
  }
  for (int n = 0; n < N; n++) {
    cpu_type_size[cpu_type[n]]++;
  }
  for (int m = 0; m < number_of_types; m++) {
    printf("    %d atoms of type %d.\n", cpu_type_size[m], m);
  }
}

static std::string get_filename_potential()
{
  std::ifstream input_run("run.in");
  if (!input_run.is_open()) {
    PRINT_INPUT_ERROR("No run.in.");
  }

  std::string line;
  std::string filename_potential;
  while (std::getline(input_run, line)) {
    std::vector<std::string> tokens = get_tokens(line);
    if (tokens.size() >= 2) {
      if (tokens[0] == "potential") {
        filename_potential = tokens[1];
      }
    }
  }
  input_run.close();
  if (filename_potential.size() == 0) {
    PRINT_INPUT_ERROR("There is no 'potential' keyword in run.in.");
  } else {
    return filename_potential;
  }
}

static std::vector<std::string> get_atom_symbols(std::string& filename_potential)
{
  std::ifstream input_potential(filename_potential);
  if (!input_potential.is_open()) {
    std::cout << "Error: cannot open " + filename_potential << std::endl;
    exit(1);
  }

  std::vector<std::string> tokens = get_tokens(input_potential);
  if (tokens.size() < 3) {
    std::cout << "The first line of the potential file should have at least 3 items." << std::endl;
    exit(1);
  }

  int number_of_types = get_int_from_token(tokens[1], __FILE__, __LINE__);
  if (tokens.size() != 2 + number_of_types) {
    std::cout << "The first line of the potential file should have " << number_of_types
              << " atom symbols." << std::endl;
    exit(1);
  }

  std::vector<std::string> atom_symbols(number_of_types);
  for (int n = 0; n < number_of_types; ++n) {
    atom_symbols[n] = tokens[2 + n];
  }

  input_potential.close();
  return atom_symbols;
}

void initialize_position(
  int& has_velocity_in_xyz, int& number_of_types, Box& box, std::vector<Group>& group, Atom& atom)
{
  std::string filename("model.xyz");
  std::ifstream input(filename);

  if (!input.is_open()) {
    PRINT_INPUT_ERROR("Failed to open model.xyz.");
  }

  std::vector<std::string> atom_symbols;
  auto filename_potential = get_filename_potential();
  atom_symbols = get_atom_symbols(filename_potential);

  read_xyz_line_1(input, atom.number_of_atoms);
  int property_offset[6] = {0, 0, 0, 0, 0, 0}; // species,pos,mass,vel,group
  int num_columns = 0;
  bool has_mass = true;
  bool has_charge = true;
  read_xyz_line_2(
    input, box, has_velocity_in_xyz, has_mass, has_charge, num_columns, property_offset, group);

  read_xyz_in_line_3(
    input,
    atom.number_of_atoms,
    has_velocity_in_xyz,
    has_mass,
    has_charge,
    num_columns,
    property_offset,
    number_of_types,
    atom_symbols,
    atom.cpu_atom_symbol,
    atom.cpu_type,
    atom.cpu_mass,
    atom.cpu_charge,
    atom.cpu_position_per_atom,
    atom.cpu_velocity_per_atom,
    group);

  input.close();

  // Post-process for cylindrical geometry
  if (box.is_cylindrical) {
    printf("\nProcessing cylindrical geometry:\n");

    // Create temporary vectors for atoms inside cylinder
    std::vector<std::string> new_cpu_atom_symbol;
    std::vector<int> new_cpu_type;
    std::vector<double> new_cpu_mass;
    std::vector<double> new_cpu_charge;
    std::vector<double> new_cpu_position;
    std::vector<double> new_cpu_velocity;

    int N_original = atom.number_of_atoms;
    int N_inside = 0;

    // Filter atoms and auto-assign groups
    for (int n = 0; n < N_original; ++n) {
      double x = atom.cpu_position_per_atom[n];
      double y = atom.cpu_position_per_atom[n + N_original];
      double z = atom.cpu_position_per_atom[n + 2 * N_original];

      if (box.is_inside_cylinder(x, y)) {
        new_cpu_atom_symbol.push_back(atom.cpu_atom_symbol[n]);
        new_cpu_type.push_back(atom.cpu_type[n]);
        new_cpu_mass.push_back(atom.cpu_mass[n]);
        new_cpu_charge.push_back(atom.cpu_charge[n]);
        new_cpu_position.push_back(x);
        new_cpu_position.push_back(y);
        new_cpu_position.push_back(z);
        new_cpu_velocity.push_back(atom.cpu_velocity_per_atom[n]);
        new_cpu_velocity.push_back(atom.cpu_velocity_per_atom[n + N_original]);
        new_cpu_velocity.push_back(atom.cpu_velocity_per_atom[n + 2 * N_original]);

        N_inside++;
      }
    }

    // Update atom data
    atom.number_of_atoms = N_inside;
    atom.cpu_atom_symbol = new_cpu_atom_symbol;
    atom.cpu_type = new_cpu_type;
    atom.cpu_mass = new_cpu_mass;
    atom.cpu_charge = new_cpu_charge;

    // Reformat positions and velocities to GPUMD layout
    atom.cpu_position_per_atom.resize(N_inside * 3);
    atom.cpu_velocity_per_atom.resize(N_inside * 3);
    for (int n = 0; n < N_inside; ++n) {
      atom.cpu_position_per_atom[n] = new_cpu_position[n * 3];
      atom.cpu_position_per_atom[n + N_inside] = new_cpu_position[n * 3 + 1];
      atom.cpu_position_per_atom[n + 2 * N_inside] = new_cpu_position[n * 3 + 2];

      atom.cpu_velocity_per_atom[n] = new_cpu_velocity[n * 3];
      atom.cpu_velocity_per_atom[n + N_inside] = new_cpu_velocity[n * 3 + 1];
      atom.cpu_velocity_per_atom[n + 2 * N_inside] = new_cpu_velocity[n * 3 + 2];
    }

    // Auto-assign groups based on radius (create group method 0 with 3 groups)
    if (group.size() == 0) {
      group.resize(1);
    }
    group[0].cpu_label.resize(N_inside);
    group[0].number = 4;  // 4 groups: frozen, outer thermostat, inner thermostat, bulk

    for (int n = 0; n < N_inside; ++n) {
      double x = atom.cpu_position_per_atom[n];
      double y = atom.cpu_position_per_atom[n + N_inside];
      group[0].cpu_label[n] = box.get_cylinder_group(x, y);
    }

    printf("  Kept %d atoms inside cylinder (removed %d atoms)\n", N_inside, N_original - N_inside);

    // Count atoms in each group
    int count_frozen = 0, count_thermo_out = 0, count_thermo_in = 0, count_bulk = 0;
    for (int n = 0; n < N_inside; ++n) {
      if (group[0].cpu_label[n] == 0) count_frozen++;
      else if (group[0].cpu_label[n] == 1) count_thermo_out++;
      else if (group[0].cpu_label[n] == 2) count_thermo_in++;
      else if (group[0].cpu_label[n] == 3) count_bulk++;
    }
    printf("  Group 0 (frozen):           %d atoms\n", count_frozen);
    printf("  Group 1 (outer thermostat): %d atoms\n", count_thermo_out);
    printf("  Group 2 (inner thermostat): %d atoms\n", count_thermo_in);
    printf("  Group 3 (bulk NVE):         %d atoms\n\n", count_bulk);
  }

  for (int m = 0; m < group.size(); ++m) {
    group[m].find_size(atom.number_of_atoms, m);
    group[m].find_contents(atom.number_of_atoms);
  }

  find_type_size(atom.number_of_atoms, number_of_types, atom.cpu_type, atom.cpu_type_size);
}

void allocate_memory_gpu(std::vector<Group>& group, Atom& atom, GPU_Vector<double>& thermo)
{
  const int N = atom.number_of_atoms;
  atom.type.resize(N);
  atom.type.copy_from_host(atom.cpu_type.data());
  for (int m = 0; m < group.size(); ++m) {
    group[m].label.resize(N);
    group[m].size.resize(group[m].number);
    group[m].size_sum.resize(group[m].number);
    group[m].contents.resize(N);
    group[m].label.copy_from_host(group[m].cpu_label.data());
    group[m].size.copy_from_host(group[m].cpu_size.data());
    group[m].size_sum.copy_from_host(group[m].cpu_size_sum.data());
    group[m].contents.copy_from_host(group[m].cpu_contents.data());
  }
  atom.mass.resize(N);
  atom.mass.copy_from_host(atom.cpu_mass.data());
  atom.charge.resize(N);
  atom.charge.copy_from_host(atom.cpu_charge.data());
  atom.position_per_atom.resize(N * 3);
  atom.position_per_atom.copy_from_host(atom.cpu_position_per_atom.data());
  atom.velocity_per_atom.resize(N * 3);
  atom.force_per_atom.resize(N * 3, 0);
  atom.virial_per_atom.resize(N * 9);
  atom.potential_per_atom.resize(N);
  thermo.resize(12);
}
