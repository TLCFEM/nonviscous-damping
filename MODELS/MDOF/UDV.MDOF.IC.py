"""Compare consistent and inconsistent initial conditions for the UDV form.

The two-degree-of-freedom system and the UDD parameters follow UDD.MDOF.py.
The velocity-driven parameters are obtained from m^v = -m^u/s^u and s^v = s^u.
"""

import os
from itertools import cycle
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt

matplotlib.rcParams.update({"font.size": 6})

M = np.eye(2)
K = np.array([[200.0, -100.0], [-100.0, 100.0]])
MU, SU = -2.0, 10.0
MV, SV = -MU / SU, SU
U0 = np.array([1.0, 0.0])
V0 = np.zeros(2)
T = 2.0
DT_REF = 5.0e-6
DT_LIST = [0.02, 0.01, 0.005, 0.0025]
BETA, GAMMA = 0.25, 0.5


def get_line_style():
    ls_tuple = [
        ("solid", (0, ())),
        ("loosely dotted", (0, (1, 4))),
        ("dotted", (0, (1, 2))),
        ("densely dotted", (0, (1, 1))),
        ("loosely dashed", (0, (5, 4))),
        ("dashed", (0, (5, 2))),
        ("densely dashed", (0, (5, 1))),
        ("loosely dashdotted", (0, (3, 4, 1, 4))),
        ("dashdotted", (0, (3, 2, 1, 2))),
        ("densely dashdotted", (0, (3, 1, 1, 1))),
        ("loosely dashdotdotted", (0, (3, 4, 1, 4, 1, 4))),
        ("dashdotdotted", (0, (3, 2, 1, 2, 1, 2))),
        ("densely dashdotdotted", (0, (3, 1, 1, 1, 1, 1))),
    ]

    for v in cycle(ls_tuple):
        yield v[1]


LS = get_line_style()


def udd_derivative(x):
    u, v, f = x[:2], x[2:4], x[4:6]
    a = -((1.0 - MU / SU) * (K @ u) + f)
    fd = -SU * f + MU * (K @ u)

    return np.concatenate((v, a, fd))


def rk4_reference():
    x = np.array([*U0, *V0, 0.0, 0.0])
    dt = DT_REF
    ref = [x.copy()]

    for _ in range(round(T / dt)):
        k1 = udd_derivative(x)
        k2 = udd_derivative(x + 0.5 * dt * k1)
        k3 = udd_derivative(x + 0.5 * dt * k2)
        k4 = udd_derivative(x + dt * k3)
        x = x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        ref.append(x.copy())

    return np.asarray(ref)


def newmark_udd(dt):
    n_steps = round(T / dt)
    u, v, f = U0.copy(), V0.copy(), np.zeros(2)
    a = -((1.0 - MU / SU) * (K @ u) + f)
    c = (2.0 - SU * dt) / (2.0 + SU * dt)
    d = MU * dt / (2.0 + SU * dt)

    time, displacement = [0.0], [u.copy()]
    for i in range(n_steps):
        u_old, v_old, a_old, f_old = u, v, a, f
        u_pred = u_old + dt * v_old + dt**2 * (0.5 - BETA) * a_old
        v_pred = v_old + dt * (1.0 - GAMMA) * a_old

        stiffness = M / (BETA * dt**2) + (1.0 - MU / SU + d) * K
        load = (
            M @ u_pred / (BETA * dt**2)
            - c * f_old
            - d * (K @ u_old)
        )

        u = np.linalg.solve(stiffness, load)
        a = (u - u_pred) / (BETA * dt**2)
        v = v_pred + GAMMA * dt * a
        f = c * f_old + d * (K @ u_old) + d * (K @ u)

        time.append((i + 1) * dt)
        displacement.append(u.copy())

    return np.asarray(time), np.asarray(displacement)


def newmark_udv(dt, g0):
    n_steps = round(T / dt)
    u, v, g = U0.copy(), V0.copy(), g0.copy()
    a = -(K @ u + g)
    c = (2.0 - SV * dt) / (2.0 + SV * dt)
    d = MV * dt / (2.0 + SV * dt)

    time, displacement = [0.0], [u.copy()]
    for i in range(n_steps):
        u_old, v_old, a_old, g_old = u, v, a, g
        u_pred = u_old + dt * v_old + dt**2 * (0.5 - BETA) * a_old
        v_pred = v_old + dt * (1.0 - GAMMA) * a_old

        stiffness = (
            M / (BETA * dt**2)
            + K
            + d * GAMMA / (BETA * dt) * K
        )
        load = (
            M @ u_pred / (BETA * dt**2)
            - c * g_old
            - d * (K @ v_old)
            - d * (K @ v_pred)
            + d * GAMMA / (BETA * dt) * (K @ u_pred)
        )

        u = np.linalg.solve(stiffness, load)
        a = (u - u_pred) / (BETA * dt**2)
        v = v_pred + GAMMA * dt * a
        g = c * g_old + d * (K @ v_old) + d * (K @ v)

        time.append((i + 1) * dt)
        displacement.append(u.copy())

    return np.asarray(time), np.asarray(displacement)


def max_error(numerical, reference, n_steps):
    stride = round(T / DT_REF) // n_steps

    return np.max(np.abs(numerical - reference[::stride, :2]))


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)

    ref = rk4_reference()
    g_consistent = MV * (K @ U0)
    g_inconsistent = np.zeros(2)

    print(f"consistent g(0)   = {g_consistent}")
    print(f"inconsistent g(0) = {g_inconsistent}")
    print(f"UDD a(0)          = {-(1.0 - MU / SU) * (K @ U0)}")
    print(f"UDV consistent    = {-(K @ U0 + g_consistent)}")
    print(f"UDV inconsistent  = {-(K @ U0 + g_inconsistent)}")

    results = {"UDD": [], "UDV consistent": [], "UDV inconsistent": []}
    histories = {}
    for dt in DT_LIST:
        n_steps = round(T / dt)

        udd = newmark_udd(dt)
        consistent = newmark_udv(dt, g_consistent)
        inconsistent = newmark_udv(dt, g_inconsistent)

        results["UDD"].append(max_error(udd[1], ref, n_steps))
        results["UDV consistent"].append(
            max_error(consistent[1], ref, n_steps)
        )
        results["UDV inconsistent"].append(
            max_error(inconsistent[1], ref, n_steps)
        )
        histories[dt] = (consistent, inconsistent)

    print(
        f"{'dt':>10} {'UDD':>14} {'UDV consistent':>16} "
        f"{'UDV inconsistent':>18}"
    )
    for i, dt in enumerate(DT_LIST):
        print(
            f"{dt:10.4f} {results['UDD'][i]:14.3e} "
            f"{results['UDV consistent'][i]:16.3e} "
            f"{results['UDV inconsistent'][i]:18.3e}"
        )

    for key in ("UDV consistent", "UDV inconsistent"):
        rates = [
            np.log2(results[key][i] / results[key][i + 1])
            for i in range(len(DT_LIST) - 1)
        ]
        print(f"{key} rates: {[f'{r:.2f}' for r in rates]}")

    fig = plt.figure(figsize=(6, 3.5))
    ax = fig.add_subplot(211)

    dt = 0.01
    consistent, inconsistent = histories[dt]
    time = consistent[0]
    stride = round(T / DT_REF) // round(T / dt)

    ax.plot(time, ref[::stride, 0], "k-", label="UDD reference", linewidth=1.0)
    ax.plot(
        time,
        consistent[1][:, 0],
        linestyle=next(LS),
        label="UDV consistent",
        linewidth=0.8,
    )
    ax.plot(
        time,
        inconsistent[1][:, 0],
        linestyle=next(LS),
        label="UDV inconsistent",
        linewidth=0.8,
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("displacement $u_1$")
    ax.set_xlim(0, 0.5)
    ax.grid(which="both", linestyle="--", linewidth=0.2)
    ax.legend(loc="lower left", ncol=3)

    ax = fig.add_subplot(2, 1, 2)
    for key, marker in (("UDV consistent", "o"), ("UDV inconsistent", "s")):
        ax.loglog(
            DT_LIST,
            results[key],
            marker=marker,
            linestyle=next(LS),
            label=key,
        )
    ax.loglog(DT_LIST, results["UDD"], "k--", label="UDD")
    ax.grid(which="both", linestyle="--", linewidth=0.2)
    ax.set_xlabel(r"$\Delta{}t$ (s)")
    ax.set_ylabel("absolute error $\\epsilon$")
    ax.legend()

    fig.tight_layout(pad=0.1)
    fig.savefig("../../PIC/UDV.MDOF.IC.pdf", bbox_inches="tight")
