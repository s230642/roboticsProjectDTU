"""
Part 4. Dynamics

1. Estimate the inertia scale I_0.
2. Set up the DH transforms and calculate the centres of mass,
   the Jacobians and the link velocities.
3. Calculate the kinetic energy and recover the inertia matrix D.
4. Calculate h(q, q_dot) using the Christoffel symbols.
5. Calculate G(q) from the gravitational potential energy.
6. Calculate the holding torques and plot the joint torques for
   the trajectory from Problem 6 or 7.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Robot parameters
mass = np.array([0.060, 0.080, 0.080, 0.040])  # kg # these should probably be adjusted
g0 = 9.81  # m/s^2

# Centre-of-mass offsets in their respective link frames, in metres.
cm1_y = -0.020
cm2_x = -0.030
cm3_x = -0.030
cm4_x, cm4_y = -0.025, 0.015

"""
Step 1. Estimate the inertia scale I_0
"""
item1_a, item1_b, item1_c = 0.020, 0.050, 0.030  # Assumed dimensions of link 1 in metres
I0 = mass[0] * (item1_b**2 + item1_c**2) / 12.0
local_inertia = I0 * np.array([
    np.diag([1.0, 0.4, 0.9]),
    np.diag([0.45, 1.4, 1.2]),
    np.diag([0.45, 1.4, 1.2]),
    np.diag([0.5, 0.5, 0.5])])

"""
Step 2a. DH parameters and forward kinematics
"""
d1 = 0.050 # base height: frame 0 -> joint 2 axis
a2 = 0.093 # length of link 2
a3 = 0.093 # length of link 3
a4 = 0.050 # joint 4 -> stylus tip

alpha1, alpha2, alpha3, alpha4 = np.pi / 2, 0.0, 0.0, 0.0
q_offset = np.array([0.0, np.pi / 2, 0.0, 0.0])
q_upright = np.array([0.0, 0.0, 0.0, 0.0])

# ----------------------------------------------------------------------

# DH table: one row per link -> [a_i, alpha_i, d_i]   (theta_i = q_i + offset_i)
DH_table = np.array([
    [0.0, alpha1, d1],
    [a2,  alpha2, 0.0],
    [a3,  alpha3, 0.0],
    [a4,  alpha4, 0.0],
])

"""
Input from Part 1-2 (Problems 3, 6 and 7)
-----------------------------------------
This part does NOT recompute the trajectory. It reads the joint trajectory
that Part1_2_Robotics.py saves after solving Problems 6/7:

    part4_trajectory.npz  (same folder as this script)
        time    (N,)    s
        q       (N, 4)  rad      joint angles, DH convention theta_2 = q_2 + pi/2
        q_dot   (N, 4)  rad/s    joint velocities
        q_ddot  (N, 4)  rad/s^2  joint accelerations

Run Part1_2_Robotics.py first to create this file.
"""
trajectory_path = Path(__file__).with_name("part4_trajectory.npz")
if not trajectory_path.exists():
    raise FileNotFoundError(
        f"{trajectory_path} not found. Run Part1_2_Robotics.py first (Problems 6/7)."
    )

with np.load(trajectory_path) as trajectory:
    time_temp = trajectory["time"]
    q_temp = trajectory["q"]
    q_dot_temp = trajectory["q_dot"]
    q_ddot_temp = trajectory["q_ddot"]

assert q_temp.shape == q_dot_temp.shape == q_ddot_temp.shape == (len(time_temp), 4), \
    "Trajectory arrays from Part 1-2 have unexpected shapes."

print("Loaded trajectory from:", trajectory_path)
print(f"Time: {time_temp[0]:.2f} to {time_temp[-1]:.2f} s")
print("Number of samples:", len(time_temp))

print("q shape:", q_temp.shape)
print("q_dot shape:", q_dot_temp.shape)
print("q_ddot shape:", q_ddot_temp.shape)

print("First joint positions [rad]:", q_temp[0])
print("First joint velocities [rad/s]:", q_dot_temp[0])
print("First joint accelerations [rad/s²]:", q_ddot_temp[0])

def dh_transform(theta, a, alpha, d):
    """Homogeneous transform A_i = Rot_z(theta) Trans_z(d) Trans_x(a) Rot_x(alpha)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def forward_kinematics(q):
    """Return the list [T_0^0, T_1^0, T_2^0, T_3^0, T_4^0] for joint vector q."""
    T = [np.eye(4)]
    for i in range(4):
        a, alpha, d = DH_table[i]
        T.append(T[-1] @ dh_transform(q[i] + q_offset[i], a, alpha, d))
    return T

def positions_of_COM(q):
    """Return the base-frame positions of CM1–CM4 in metres."""
    T = forward_kinematics(q)
    # T_Ci^0 = T_i^0 @ Trans(offset_Ci). Its last column gives p_Ci^0.

    # T[1] = T_1^0, T[2] = T_2^0, etc.
    # The first three entries of each last column give that frame's origin.

    # 1. Start at DH frame 1 and move 20 mm along its local -y_1.
    # T_C1^0 = T_1^0 @ Trans_y(-0.020).
    offset_CM1 = np.eye(4)
    offset_CM1[1, 3] = cm1_y
    T_C1_in_0 = T[1] @ offset_CM1

    # 2. Start at DH frame 2 and move 30 mm along its local -x_2.
    # T_C2^0 = T_2^0 @ Trans_x(-0.030).
    offset_CM2 = np.eye(4)
    offset_CM2[0, 3] = cm2_x
    T_C2_in_0 = T[2] @ offset_CM2

    # 3. Start at DH frame 3 and move 30 mm along its local -x_3.
    # T_C3^0 = T_3^0 @ Trans_x(-0.030).
    offset_CM3 = np.eye(4)
    offset_CM3[0, 3] = cm3_x
    T_C3_in_0 = T[3] @ offset_CM3

    # 4. Start at DH frame 4 and move 25 mm along its local -x_4
    #    and 15 mm along its local +y_4.
    # T_C4^0 = T_4^0 @ Trans_x(-0.025) @ Trans_y(0.015).
    offset_CM4 = np.eye(4)
    offset_CM4[:3, 3] = [cm4_x, cm4_y, 0.0]
    T_C4_in_0 = T[4] @ offset_CM4

    # 5. Take the first three entries of the last column of each CM transform.
    p_C1_in_0 = T_C1_in_0[:3, 3]
    p_C2_in_0 = T_C2_in_0[:3, 3]
    p_C3_in_0 = T_C3_in_0[:3, 3]
    p_C4_in_0 = T_C4_in_0[:3, 3]

    # Return one row per centre of mass, in order from CM1 to CM4.
    return np.stack([p_C1_in_0, p_C2_in_0, p_C3_in_0, p_C4_in_0])


"""
Step 2b. Find linear and angular velocities using the Jacobian
"""

def linear_jacobian(q, i):
    """Return the linear Jacobian of the centre of mass of link i."""
    T = forward_kinematics(q)
    p_Ci = positions_of_COM(q)[i - 1]
    Jacobian_vi = np.zeros((3, 4))

    # Only joints 1 through i affect link i.
    for j in range(1, i + 1):
        # Joint j rotates about the z-axis of frame j-1.
        joint_axis = T[j - 1][:3, 2]
        joint_origin = T[j - 1][:3, 3]

        # J_v,i[:, j] = z_(j-1)^0 x (p_Ci^0 - o_(j-1)^0), for j <= i.
        # Take the cross product with the vector from the joint to CM_i.
        Jacobian_vi[:, j - 1] = np.cross(joint_axis, p_Ci - joint_origin)

    return Jacobian_vi


def linear_velocity(q, q_dot, i):
    """Return the linear velocity of the centre of mass of link i in m/s."""
    Jacobian_vi = linear_jacobian(q, i)
    # v_Ci = J_v,i @ q_dot.
    v_Ci = Jacobian_vi @ q_dot
    return v_Ci


def angular_jacobian(q, i):
    """Return the angular Jacobian of link i."""
    T = forward_kinematics(q)
    Jacobian_omega_i = np.zeros((3, 4))

    # Put each contributing joint's rotation axis in its column.
    # The columns for joints after link i stay zero.
    for j in range(1, i + 1):
        joint_axis = T[j - 1][:3, 2]
        # J_omega,i[:, j] = z_(j-1)^0, for j <= i.
        Jacobian_omega_i[:, j - 1] = joint_axis

    return Jacobian_omega_i


def angular_velocity(q, q_dot, i):
    """Return the angular velocity of link i in rad/s."""
    Jacobian_omega_i = angular_jacobian(q, i)
    omega_i = Jacobian_omega_i @ q_dot
    return omega_i


"""
Step 3. Calculate the kinetic energy K and joint inertia matrix D
"""

def kinetic_energy(q, q_dot):
    """Return translational, rotational and total kinetic energies in joules."""
    T = forward_kinematics(q)
    K_trans = np.zeros(4)
    K_rot = np.zeros(4)

    for i in range(1, 5):
        v_Ci = linear_velocity(q, q_dot, i)
        omega_i = angular_velocity(q, q_dot, i)

        # Express link i's inertia tensor in base coordinates.
        rotation = T[i][:3, :3]
        inertia_in_base = rotation @ local_inertia[i - 1] @ rotation.T

        # K_i = 0.5 * m_i * (v_Ci.T @ v_Ci) + 0.5 * (omega_i.T @ I_i^0 @ omega_i).
        # K_i =          K_trans[i - 1]     +           K_rot[i - 1]
        K_trans[i - 1] = 0.5 * mass[i - 1] * (v_Ci @ v_Ci)
        K_rot[i - 1] = 0.5 * (omega_i @ inertia_in_base @ omega_i)

    K_links = K_trans + K_rot  # [K1, K2, K3, K4]
    K_total = K_links.sum()

    return K_trans, K_rot, K_links, K_total


def inertia_matrix_from_energy(q):
    """Recover the 4-by-4 joint inertia matrix D(q) from kinetic energy."""
    D = np.zeros((4, 4))
    unit_rates = np.eye(4)
    single_joint_energy = np.zeros(4)

    # Move one joint at unit speed to isolate its squared term.
    for j in range(4):
        _, _, _, single_joint_energy[j] = kinetic_energy(q, unit_rates[j])
        D[j, j] = 2 * single_joint_energy[j]

    # Move two joints at unit speed and subtract their individual energies.
    # The energy left over is the cross term D[j, k].
    for j in range(4):
        for k in range(j + 1, 4):
            _, _, _, pair_energy = kinetic_energy(q, unit_rates[j] + unit_rates[k])
            D[j, k] = pair_energy - single_joint_energy[j] - single_joint_energy[k]
            D[k, j] = D[j, k]

    return D


"""
Step 4. Calculate h(q, q_dot) using the Christoffel symbols
"""

def inertia_matrix_derivatives(q, step=1e-6):
    """Return the four derivative matrices dD/dq1, ..., dD/dq4."""
    q = np.asarray(q, dtype=float)
    derivative_D = np.zeros((4, 4, 4))

    # Differentiate each entry of D with respect to q1, then q2, q3 and q4.
    # For each derivative, change only the corresponding joint angle.
    for joint in range(4):
        q_plus = q.copy()
        q_minus = q.copy()
        q_plus[joint] += step
        q_minus[joint] -= step

        D_plus = inertia_matrix_from_energy(q_plus)
        D_minus = inertia_matrix_from_energy(q_minus)

        # Use the central difference to approximate the derivative.
        derivative_D[joint] = (D_plus - D_minus) / (2.0 * step)

    return derivative_D


def christoffel_symbols(q):
    """Return c[i, j, k], with the last index selecting the output joint."""
    derivative_D = inertia_matrix_derivatives(q)
    c = np.zeros((4, 4, 4))

    # derivative_D[r, a, b] is the derivative of D[a, b] with respect to q[r].
    for i in range(4):
        for j in range(4):
            for k in range(4):
                # c_ijk = 1/2 * (dD_kj/dq_i + dD_ki/dq_j - dD_ij/dq_k)
                c[i, j, k] = 0.5 * (
                    derivative_D[i, k, j]
                    + derivative_D[j, k, i]
                    - derivative_D[k, i, j]
                )

    return c


def velocity_dependent_term(q, q_dot):
    """Return h = C(q, q_dot) @ q_dot in N m."""
    c = christoffel_symbols(q)
    
    h = np.zeros(4)
    # For h1, use the coefficients whose last index is 1 in the maths.
    # In Python that is c[i, j, 0]. Do the same for h2, h3 and h4.
    for k in range(4):
        for i in range(4):
            for j in range(4):
                # h_k = sum over i, j of c_ijk * q_dot[i] * q_dot[j].
                h[k] += c[i, j, k] * q_dot[i] * q_dot[j]

    return h


"""
Step 5. Calculate G
"""

def link_potential_energies(q):
    """Return [P1, P2, P3, P4] in joules."""
    # 1. Get the height of each centre of mass from its base-frame z coordinate.
    p_COM = positions_of_COM(q)
    heights = p_COM[:, 2]
    
    # Pi = mi * g0 * hi for each link.
    P_links = mass * g0 * heights
    return P_links


def potential_energy(q):
    """Return the total gravitational potential energy in joules."""
    # 2. Add the potential energies of the four links.
    P_links = link_potential_energies(q)
    P_total = P_links.sum()
    return P_total


def gravity_vector(q, step=1e-6):
    """Return [G1, G2, G3, G4] in N m."""
    q = np.asarray(q, dtype=float)
    G = np.zeros(4)

    # 3. Differentiate P with respect to q1, q2, q3 and q4.
    for joint in range(4):
        # Change this joint angle and keep the other three fixed.
        q_plus = q.copy()
        q_minus = q.copy()
        q_plus[joint] += step
        q_minus[joint] -= step

        # Use the same central difference as for the derivatives of D.
        P_plus = potential_energy(q_plus)
        P_minus = potential_energy(q_minus)
        G[joint] = (P_plus - P_minus) / (2.0 * step)

    return G


def joint_torques(q, q_dot, q_ddot):
    """Return [tau1, tau2, tau3, tau4] in N m."""
    D = inertia_matrix_from_energy(q)
    h = velocity_dependent_term(q, q_dot)
    G = gravity_vector(q)

    # Add the torques due to acceleration, joint motion and gravity.
    # tau = D(q) @ q_ddot + h(q, q_dot) + G(q).
    tau = D @ q_ddot + h + G
    return tau

def main():
    # Part 1. Print an example from the saved trajectory.
    sample = len(time_temp) // 2
    q_sample = q_temp[sample]
    q_dot_sample = q_dot_temp[sample]
    q_ddot_sample = q_ddot_temp[sample]

    print(f"\nExample from the saved trajectory at t = {time_temp[sample]:.3f} s")
    print("Estimated inertia scale I_0 [kg m^2]:", I0)
    print("Link 2 inertia divided by I_0:\n", local_inertia[1] / I0)

    K_trans, K_rot, K_links, K_total = kinetic_energy(q_sample, q_dot_sample)

    for i in range(4):
        print(
            f"Link {i + 1}: K_trans = {K_trans[i]:.6e} J, "
            f"K_rot = {K_rot[i]:.6e} J, K{i + 1} = {K_links[i]:.6e} J"
        )

    D = inertia_matrix_from_energy(q_sample)
    h = velocity_dependent_term(q_sample, q_dot_sample)
    G = gravity_vector(q_sample)
    inertia_torque = D @ q_ddot_sample

    print("Total kinetic energy [J]:", K_total)
    print("D at the trajectory sample:\n", D)
    print("K calculated using D [J]:", 0.5 * (q_dot_sample @ D @ q_dot_sample))
    print("Potential energy per link [J]:", link_potential_energies(q_sample))
    print("Total potential energy [J]:", potential_energy(q_sample))
    print("D @ q_ddot [N m]:", inertia_torque)
    print("h = C @ q_dot [N m]:", h)
    print("G [N m]:", G)
    print("Total joint torques [N m]:", inertia_torque + h + G)

    # Part 2. Compute the holding torques and the full trajectory torques.
    holding_torques = joint_torques(q_upright, np.zeros(4), np.zeros(4))
    print("\nHolding torques in the upright pose [N m]:",
          np.round(holding_torques, 6))

    torques = np.zeros((len(time_temp), 4))
    for sample in range(len(time_temp)):
        torques[sample] = joint_torques(
            q_temp[sample], q_dot_temp[sample], q_ddot_temp[sample]
        )

    print("\nTrajectory torques [N m]")
    print("Time [s]        tau1        tau2        tau3        tau4")
    for time, torque_row in zip(time_temp, torques):
        values = " ".join(f"{torque:11.6f}" for torque in torque_row)
        print(f"{time:8.3f} {values}")

    figure, axes = plt.subplots(2, 2, sharex=True, figsize=(10, 6))
    for joint, axis in enumerate(axes.flat):
        axis.plot(time_temp, torques[:, joint])
        axis.set_title(f"Joint {joint + 1}")
        axis.set_xlabel("Time [s]")
        axis.set_ylabel("Torque [N m]")
        axis.grid(True)

    figure.suptitle("Joint torques for the trajectory")
    figure.tight_layout()

    output_folder = Path(__file__).parent
    output_folder.mkdir(parents=True, exist_ok=True)
    plot_path = output_folder / "joint_torques.png"
    figure.savefig(plot_path, dpi=200)
    plt.close(figure)
    print(f"\nSaved torque plot to {plot_path}")

if __name__ == "__main__":
    main()
