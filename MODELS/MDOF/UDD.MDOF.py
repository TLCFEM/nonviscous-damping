import os
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np

M = np.eye(2)
K = np.array([[200.0, -100.0], [-100.0, 100.0]])
m, s = -2.0, 10.0
T = 2.0
DT_REF = 5.0e-6
DT_LIST = [0.02, 0.01, 0.005, 0.0025]

MODEL = """
node 1 0 0
node 2 1 0
node 3 2 0

material Elastic1D 1 100

element Spring01 1 1 2 1
element Spring01 2 2 3 1
mass 3 2 1 1
mass 4 3 1 1

fix 1 U1 1
fix 2 U2 1 2 3

recorder 1 hdf5 Node U 2
recorder 2 hdf5 Node U 3

initial displacement 1 1 2
initial acceleration -240 1 2
initial acceleration 120 1 3

step dynamic 1 {time}
set ini_step_size {dt}
set fixed_step_size 1

integrator {integrator}

converger AbsIncreDisp 2 1E-14 10 0

analyze

save recorder 1
save recorder 2

exit
"""


def state_derivative(x):
    u, v, f = x[:2], x[2:4], x[4:6]
    ku = K @ u
    a = -((1.0 - m / s) * ku + f)
    fd = -s * f + m * ku

    return np.concatenate((v, a, fd))


def rk4_reference():
    x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    dt = DT_REF
    ref = [x.copy()]

    for _ in range(round(T / dt)):
        k1 = state_derivative(x)
        k2 = state_derivative(x + 0.5 * dt * k1)
        k3 = state_derivative(x + 0.5 * dt * k2)
        k4 = state_derivative(x + dt * k3)
        x = x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        ref.append(x.copy())

    return np.asarray(ref)


def run_suanpan(dt, integrator):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        model = MODEL.format(time=T, dt=dt, integrator=integrator)
        (tmp / "model.sp").write_text(model)

        subprocess.run(
            ["suanpan", "-nc", "-f", "model.sp"],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=True,
        )

        with h5py.File(tmp / "R1-U.h5", "r") as f:
            u1 = f["R1-U/R1-U2"][:, 1]
        with h5py.File(tmp / "R2-U.h5", "r") as f:
            u2 = f["R2-U/R2-U3"][:, 1]

    return np.column_stack((u1, u2))


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)

    ref = rk4_reference()

    configurations = {
        "UDD": "UDDNewmark 1 .25 .5 -2 0 10 0",
        "UDA": f"UDANewmark 1 .25 .5 {25.0 / 18.0} 0 {25.0 / 3.0} 0",
    }

    errors = {key: [] for key in configurations}
    for dt in DT_LIST:
        n_steps = round(T / dt)
        stride = round(T / DT_REF) // n_steps
        ref_sample = ref[::stride]
        for key, integrator in configurations.items():
            numerical = run_suanpan(dt, integrator)
            errors[key].append(np.max(np.abs(numerical - ref_sample[:, :2])))

    print(f"{'dt':>10} {'UDD error':>14} {'UDA error':>14} {'rate':>8}")
    for i, dt in enumerate(DT_LIST):
        rate = (
            "-"
            if i == 0
            else f"{np.log2(errors['UDD'][i - 1] / errors['UDD'][i]):.2f}"
        )
        print(
            f"{dt:10.4f} {errors['UDD'][i]:14.3e} "
            f"{errors['UDA'][i]:14.3e} {rate:>8}"
        )
