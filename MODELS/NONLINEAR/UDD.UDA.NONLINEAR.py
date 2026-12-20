import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import linregress

MASS = 1.0
K_LINEAR = 100.0
K_CUBIC = 100.0
U0 = 1.0
V0 = 0.0
T = 5.0
DT_REF = 5.0e-6
DT_LIST = [0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625]

# UDD parameters and the equivalent UDA parameters obtained from map([-2], [10]).
M_UDD, S_UDD = -2.0, 10.0
M_UDA, S_UDA = 25.0 / 18.0, 25.0 / 3.0

EXPRESSION = f"{K_LINEAR:.0f}*x+{K_CUBIC:.0f}*x^3"

MODEL = """
node 1 0 0
node 2 1 0

expression SimpleScalar 1 x {expression}
material CustomElastic1D 1 1

element T2D2 1 1 2 1 1
element Mass 2 2 1 1

fix2 1 1 1
fix2 2 2 1 2

hdf5recorder 1 Node U 2

initial displacement {u0} 1 2
initial acceleration {a0} 1 2

step dynamic 1 {time}
set ini_step_size {dt}
set fixed_step_size 1

integrator {integrator}

converger AbsIncreDisp 2 1E-14 10 0

analyze

save recorder 1

exit
"""


def force(u):
    return K_LINEAR * u + K_CUBIC * u**3


def deriv_udd(state):
    u, v, f = state
    r = force(u)
    a = (-(1.0 - M_UDD / S_UDD) * r - f) / MASS
    return np.array([v, a, -S_UDD * f + M_UDD * r])


def deriv_uda(state):
    u, v, f = state
    r = force(u)
    c = 1.0 - M_UDA / S_UDA
    a = -(r + f) / (c * MASS)
    return np.array([v, a, -S_UDA * f + M_UDA * MASS * a])


def rk4_reference(deriv, x0, dt, t_end):
    n_steps = round(t_end / dt)
    x = np.asarray(x0, dtype=float)
    result = np.empty((n_steps + 1, x.size))
    result[0] = x

    for i in range(1, n_steps + 1):
        k1 = deriv(x)
        k2 = deriv(x + 0.5 * dt * k1)
        k3 = deriv(x + 0.5 * dt * k2)
        k4 = deriv(x + dt * k3)
        x = x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        result[i] = x

    return np.linspace(0.0, t_end, n_steps + 1), result


def find_suanpan():
    candidates = [
        os.environ.get("SUANPAN_BIN"),
        shutil.which("suanpan"),
        Path(__file__).resolve().parents[3] / "suanPan" / "build" / "suanPan",
        Path(__file__).resolve().parents[3] / "suanPan" / "build" / "dist" / "bin" / "suanPan",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError(
        "Cannot locate the suanPan executable. Build ../suanPan in Release mode "
        "or set SUANPAN_BIN."
    )


def run_suanpan(dt, integrator, a0):
    binary = find_suanpan()
    env = os.environ.copy()
    env.update(
        {
            "OMP_WAIT_POLICY": "PASSIVE",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        model = MODEL.format(
            expression=EXPRESSION,
            u0=U0,
            a0=a0,
            time=T,
            dt=dt,
            integrator=integrator,
        )
        (tmp / "model.sp").write_text(model)

        subprocess.run(
            [str(binary), "-np", "-f", "model.sp"],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

        with h5py.File(tmp / "R1-U.h5", "r") as f:
            data = f["R1-U/R1-U2"][:]

    return data[:, 0], data[:, 1]


def generate():
    r0 = force(U0)
    a0_udd = -(1.0 - M_UDD / S_UDD) * r0 / MASS
    a0_uda = -r0 / ((1.0 - M_UDA / S_UDA) * MASS)

    configurations = {
        "UDD": (
            f"UDDNewmark 1 .25 .5 {M_UDD:g} 0 {S_UDD:g} 0",
            a0_udd,
            deriv_udd,
        ),
        "UDA": (
            f"UDANewmark 1 .25 .5 {M_UDA:.17g} 0 {S_UDA:.17g} 0",
            a0_uda,
            deriv_uda,
        ),
    }

    t_ref, references = {}, {}
    for key, (_, _, deriv) in configurations.items():
        t_ref[key], references[key] = rk4_reference(
            deriv, [U0, V0, 0.0], DT_REF, T
        )

    ref_difference = np.max(
        np.abs(references["UDD"][:, 0] - references["UDA"][:, 0])
    )
    print(f"max |u_RK4(UDD) - u_RK4(UDA)| = {ref_difference:.3e}")

    results = {key: {} for key in configurations}
    errors = {key: [] for key in configurations}

    for dt in DT_LIST:
        n_steps = round(T / dt)
        for key, (integrator, a0, _) in configurations.items():
            time, displacement = run_suanpan(dt, integrator, a0)
            if len(time) != n_steps + 1:
                raise RuntimeError(f"Unexpected number of records for dt={dt}.")
            ref = np.interp(time, t_ref[key], references[key][:, 0])
            results[key][dt] = (time, displacement, displacement - ref)
            errors[key].append(np.max(np.abs(displacement - ref)))

    print(
        f"{'dt':>10} {'UDD error':>14} {'UDA error':>14} "
        f"{'rate UDD':>9} {'rate UDA':>9}"
    )
    for i, dt in enumerate(DT_LIST):
        if i == 0:
            rate_udd = rate_uda = "-"
        else:
            rate_udd = f"{np.log2(errors['UDD'][i - 1] / errors['UDD'][i]):.2f}"
            rate_uda = f"{np.log2(errors['UDA'][i - 1] / errors['UDA'][i]):.2f}"
        print(
            f"{dt:10.6f} {errors['UDD'][i]:14.3e} {errors['UDA'][i]:14.3e} "
            f"{rate_udd:>9} {rate_uda:>9}"
        )

    max_difference = max(
        np.max(np.abs(results["UDD"][dt][1] - results["UDA"][dt][1]))
        for dt in DT_LIST
    )
    print(f"max |u_UDD - u_UDA| = {max_difference:.3e}")

    matplotlib.rcParams.update({"font.size": 6})
    fig = plt.figure(figsize=(6, 3.5))
    ax = fig.add_subplot(211)

    sample_dt = DT_LIST[1]
    ax.plot(
        t_ref["UDD"][:: round(sample_dt / DT_REF)],
        references["UDD"][:: round(sample_dt / DT_REF), 0],
        "k-",
        linewidth=0.8,
        label="RK4 reference",
    )
    ax.plot(
        results["UDD"][sample_dt][0],
        results["UDD"][sample_dt][1],
        linestyle=(0, (5, 2)),
        linewidth=0.8,
        label=f"UDD ($\\Delta t=${sample_dt:g})",
    )
    ax.plot(
        results["UDA"][sample_dt][0],
        results["UDA"][sample_dt][1],
        linestyle=(0, (1, 2)),
        linewidth=0.8,
        label=f"UDA ($\\Delta t=${sample_dt:g})",
    )
    ax.set_xlim(0, T)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("displacement")
    ax.grid(which="both", linestyle="--", linewidth=0.2)
    ax.legend(loc="lower right", ncol=2)

    ax = fig.add_subplot(212)
    error_x = np.asarray(DT_LIST)
    for key, marker, color in (("UDD", "o", "C0"), ("UDA", "x", "C1")):
        error_y = np.asarray(errors[key])
        fit = linregress(np.log(error_x), np.log(error_y))
        ax.loglog(
            error_x,
            np.exp(fit.intercept) * error_x**fit.slope,
            linestyle="--",
            color=color,
            linewidth=0.6,
            label=f"{key} slope {fit.slope:.3f} ($r^2=${fit.rvalue**2:.3f})",
        )
        ax.loglog(
            error_x,
            error_y,
            marker=marker,
            linestyle="none",
            color=color,
            label=key,
        )
    ax.set_xlabel(r"$\Delta{}t$ (s)")
    ax.set_ylabel("absolute error $\\epsilon$")
    ax.grid(which="both", linestyle="--", linewidth=0.2)
    ax.legend(ncol=2)
    fig.tight_layout(pad=0.1)
    fig.savefig("../../PIC/NONLINEAR.pdf")


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)
    generate()
