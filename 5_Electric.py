## Python code for simulating coupled electrical conduction and Joule heating,
## used as case for students to complete as part of the B1 Finite elements module at Oxford


YourName = "Tanya Giridharan"

from Utility_Functions import Check_Imports
Check_Imports()

## python imports
from ufl import Measure, inner, grad, dx
from dolfinx import fem
import time as python_time
Run_Start = python_time.time()

## local imports
from MeshGenerators import generate_mesh_ZigZagConductor, plot_mesh, INLET_TAG, OUTLET_TAG
from DOFspaces import Create_DOFs_Scalar, apply_solution_bcs
from Utility_Functions import Create_linear_solver
from PlottingHelper import plot_electric_field, plot_electric_thermal_fields

# region Parameters
"""
This section defines the physical and numerical input parameters for the simulation.
"""
L_Domain   = 60.0e-3        # Length of the device [m]
H_Domain   = 15.0e-3        # Height of the end pads [m]
pad_length = 10.0e-3        # Length of each wide end pad [m]
path_width = 1.0e-3         # Width of the PCB trace [m]

# Select appropriate mesh resolution here

# Use a finer mesh in the thin 1 mm conductor than in the larger pads.
# Final discretisation selected following sensitivity testing.
# Halving both mesh sizes changed the maximum temperature by only
# approximately 0.025%, so further refinement gave negligible change
# in the reported solution while substantially increasing the DOF count.
dx_pad     = 1.0e-3       # 1.0 mm in the large pads
dx_path    = 0.25e-3   # 0.25 mm in the thin conducting path

# Quadratic interpolation is retained because Joule heating depends on
# grad(V). A comparison with linear elements on the same mesh changed
# Tmax by only approximately 0.29%, indicating low order sensitivity.
order_V = 2        # Order of the finite element space for electric potential
order_T = 2          # Order of the finite element space for temperature

resistivity = 1.0e-6               # Electrical resistivity [ohm m]
conductivity = 1.0 / resistivity   # Electrical conductivity [S/m]
applied_current = 1.0e3            # Total applied current (per out-of-plane m) [A]
current_density = applied_current / H_Domain # Current density at the left boundary [A/m²]
thermal_conductivity = 1.0         # Thermal conductivity  [W/(m K)]

# endregion

# region Electric Model setup
"""
This section creates all the object needed for running the simulation:
- creating the finite element mesh and function spaces
- defining the weak forms for the electrical and thermal problems
- setting up boundary conditions
- creating the linear solvers for the static problems
"""

## Generate mesh
mesh, facet_tags = generate_mesh_ZigZagConductor(L_Domain, H_Domain, pad_length, path_width, dx_pad, dx_path)
plot_mesh(mesh, "Electric_mesh.png", title="Mesh used by "+YourName, StudentName=YourName)

## Define function spaces
voltage, _, voltage_test, voltage_trial, add_dirichlet_bc_voltage = Create_DOFs_Scalar(mesh, order_V, facet_tags)

ds = Measure("ds", domain=mesh, subdomain_data=facet_tags)

## Define weak form for steady electrical conduction

# Electrical residual:
# integral_Omega sigma * grad(delta_V).grad(V) dOmega
# + integral_Gamma_left i_ext * delta_V dGamma

F_electric = (
    inner(
        grad(voltage_test),
        conductivity * grad(voltage)
    ) * dx
    + voltage_test * current_density * ds(INLET_TAG)
)

# Electrical tangent/stiffness form.
# The prescribed current does not depend on V, so the boundary
# current term does not contribute to K.
K_electric = (
    inner(
        grad(voltage_test),
        conductivity * grad(voltage_trial)
    ) * dx
)

## Electrical boundary conditions: current input at left, grounded at right
electric_bcs = [
    add_dirichlet_bc_voltage(OUTLET_TAG, value=0.0),
]
apply_solution_bcs(voltage, electric_bcs)

## Set up electrical solver
F_electric_Vec = fem.form(F_electric)
K_electric_Mat = fem.form(K_electric)
K_electric_matrix = fem.petsc.assemble_matrix(K_electric_Mat, bcs=electric_bcs)
K_electric_matrix.assemble()

delta_voltage = voltage.copy()
electric_solver = Create_linear_solver(K_electric_matrix, mesh)
# endregion

# region Electrical solve
"""
This section solves the static electrical conduction problem:
- assemble the residual force vector
- solve for the voltage increment
- update the voltage field
"""

rhs = fem.petsc.assemble_vector(F_electric_Vec)
rhs.scale(-1.0)
fem.petsc.apply_lifting(rhs, [K_electric_Mat], [electric_bcs], x0=[voltage.x.petsc_vec])
fem.petsc.set_bc(rhs, electric_bcs, x0=voltage.x.petsc_vec)

delta_voltage.x.array[:] = 0.0
electric_solver.solve(rhs, delta_voltage.x.petsc_vec)

voltage.x.array[:] = voltage.x.array + delta_voltage.x.array
apply_solution_bcs(voltage, electric_bcs)

plot_electric_field(voltage,mesh,"Electric_voltage.png")
# endregion

# TEMPORARY: stop here while testing the electrical problem.
# raise SystemExit

# endregion

# region Thermal problem
"""
This section solves the static thermal problem:
- calculate the Joule heating induced by the electrical field
- use this heating as the source term in the thermal weak form
- solve and plot the resulting temperature field
"""

temperature, _, temperature_test, temperature_trial, add_dirichlet_bc_temperature = Create_DOFs_Scalar(mesh, order_T, facet_tags)

# Complete the implementation of the the thermal problem:
# - define the weak forms for F and K, including the Joule heating term as a source
# - assemble the force vector and stiffness matrix
# - create and apply the boundary conditions
# - solve for the temperature
# Hint: The above electric problem also solves a static problem, you can use a similar approach here.

# Joule-heating source generated by the solved electric field.
#
# Q = sigma * grad(V).grad(V)
#
# Since grad(V).grad(V) = |grad(V)|^2, the heating source
# should be non-negative for positive electrical conductivity.
joule_heating = (
    conductivity
    * inner(
        grad(voltage),
        grad(voltage)
    )
)

# Thermal weak-form residual:
#
# integral_Omega [
#     kappa * grad(delta_T).grad(T)
#     - Q * delta_T
# ] dOmega = 0
#
F_thermal = (
    inner(
        grad(temperature_test),
        thermal_conductivity * grad(temperature)
    ) * dx
    - temperature_test * joule_heating * dx
)

# Thermal tangent/stiffness form.
#
# The Joule-heating source was calculated from the already-solved
# voltage field and therefore does not depend on temperature in
# this one-way-coupled model.
K_thermal = (
    inner(
        grad(temperature_test),
        thermal_conductivity * grad(temperature_trial)
    ) * dx
)

# Both end pads are held at T = 0 degrees C.
thermal_bcs = [
    add_dirichlet_bc_temperature(
        INLET_TAG,
        value=0.0,
    ),
    add_dirichlet_bc_temperature(
        OUTLET_TAG,
        value=0.0,
    ),
]

# Ensure the current temperature field satisfies the prescribed BCs.
apply_solution_bcs(
    temperature,
    thermal_bcs,
)

# Convert the UFL residual and tangent expressions into finite-element forms.
F_thermal_Vec = fem.form(F_thermal)
K_thermal_Mat = fem.form(K_thermal)

# Assemble the thermal stiffness matrix while enforcing
# the prescribed temperature boundary conditions.
K_thermal_matrix = fem.petsc.assemble_matrix(
    K_thermal_Mat,
    bcs=thermal_bcs,
)

K_thermal_matrix.assemble()

# Store the temperature increment produced by the linear solve.
delta_temperature = temperature.copy()

# Create the same type of linear solver used for the electrical problem.
thermal_solver = Create_linear_solver(
    K_thermal_matrix,
    mesh,
)

# Assemble the thermal residual vector.
rhs_thermal = fem.petsc.assemble_vector(
    F_thermal_Vec
)
# The incremental solve has the form:
#
# K * delta_T = -F
#
rhs_thermal.scale(-1.0)

fem.petsc.apply_lifting(
    rhs_thermal,
    [K_thermal_Mat],
    [thermal_bcs],
    x0=[temperature.x.petsc_vec],
)

fem.petsc.set_bc(
    rhs_thermal,
    thermal_bcs,
    x0=temperature.x.petsc_vec,
)

# Initialise the temperature increment.
delta_temperature.x.array[:] = 0.0

# Solve the linear thermal system.
thermal_solver.solve(
    rhs_thermal,
    delta_temperature.x.petsc_vec,
)

# Update the temperature field.
temperature.x.array[:] = (
    temperature.x.array
    + delta_temperature.x.array
)

# Re-apply the prescribed temperatures exactly after the update.
apply_solution_bcs(
    temperature,
    thermal_bcs,
)

# Simple numerical checks used later for verification/refinement.
print(
    f"Voltage range: "
    f"{voltage.x.array.min():.6e} to "
    f"{voltage.x.array.max():.6e} V"
)

print(
    f"Maximum nodal temperature: "
    f"{temperature.x.array.max():.6e} deg C"
)

plot_electric_thermal_fields(voltage,temperature,mesh,"Include_In_Report.png",StudentName=YourName)

print(f"Total run time: {python_time.time() - Run_Start:.2f} s")
# endregion
