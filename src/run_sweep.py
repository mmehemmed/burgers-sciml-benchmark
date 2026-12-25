import os
import subprocess
import sys

VISCOSITIES = [0.01 / 3.141592653589793, 1e-3, 5e-4]
LOSS_TYPES = ["l2", "huber"]
SEEDS = [0, 1, 2, 3, 4]  # change to list(range(10)) for 10 seeds

python = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)  # always run from project root so data/ paths never break
os.makedirs("data", exist_ok=True)

log_file = "data/sweep_results.txt"

with open(log_file, "a") as f:
    for nu in VISCOSITIES:
        # 1. Generate ground truth ONCE per viscosity
        print(f"\n=== [1/3] Ground Truth for nu={nu:.6f} ===")
        subprocess.run([python, "src/ground_truth.py", str(nu)], check=True)

        # 2. Run FDM & Pure NN ONCE per viscosity
        print(f"\n=== [2/3] Baselines (FDM + Pure NN) for nu={nu:.6f} ===")
        res_fdm = subprocess.run(
            [python, "src/math_solver.py", "--nu", str(nu)],
            capture_output=True, text=True, check=True
        )
        res_nn = subprocess.run(
            [python, "src/train_nn.py", "--seed", "42"],
            capture_output=True, text=True, check=True
        )
        print(res_fdm.stdout)
        print(res_nn.stdout)
        f.write(f"\n=== BASELINES nu={nu:.6f} ===\n")
        f.write(res_fdm.stdout + "\n")
        f.write(res_nn.stdout + "\n")
        f.flush()

        # 3. Sweep all losses and seeds using that SAME ground_truth.npz
        for loss in LOSS_TYPES:
            for seed in SEEDS:
                print(f"\n--- [3/3] PINN: nu={nu:.6f} | loss={loss} | seed={seed} ---")
                res_train = subprocess.run(
                    [python, "src/train_pinn.py", "--nu", str(nu), "--loss", loss, "--seed", str(seed)],
                    capture_output=True, text=True, check=True
                )
                print(res_train.stdout)

                res_eval = subprocess.run(
                    [python, "src/evaluate.py"],
                    capture_output=True, text=True, check=True
                )
                print(res_eval.stdout)

                f.write(f"\n=== nu={nu:.6f} | loss={loss} | seed={seed} ===\n")
                f.write(res_train.stdout + "\n")
                f.write(res_eval.stdout + "\n")
                f.flush()

print(f"\nDone! Everything saved to {log_file}")