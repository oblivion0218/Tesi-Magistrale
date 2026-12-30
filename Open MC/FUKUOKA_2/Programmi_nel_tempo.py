from pathlib import Path
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent
ENRICH_DIR = BASE_DIR / "enrich_deg"
POWER_DIR = ENRICH_DIR / "power"

PYTHON_EXE = sys.executable


def main():
    print("=== FASE 1: Avvio run_max.py in enrich_deg ===")
    subprocess.run(
        [PYTHON_EXE, "run_max.py"],
        cwd=ENRICH_DIR,
        check=True,
    )

    print("=== FASE 2: Avvio run_pot.py in enrich_deg/power ===")
    subprocess.run(
        [PYTHON_EXE, "run_pot.py"],
        cwd=POWER_DIR,
        check=True,
    )

    print("Tutte le simulazioni sono terminate con successo.")


if __name__ == "__main__":
    main()