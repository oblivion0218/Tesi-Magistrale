# DEVO FARE BISEZIONE PER OGNI VALORE INTERO DI a_int su un SOLO dato
# CERCANDO LA COMPATIBILITÀ CON K_MAX
import os
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import papermill as pm
from scipy.optimize import curve_fit


def parse_kmax_file(filename):
    data = []
    with open(filename, 'r', encoding='utf-8') as file:
        lines = file.readlines()

    for line in lines[2:]:
        line = line.strip()
        if not line or line.startswith('-'):
            continue

        cols = [col.strip() for col in line.split('|')]
        if len(cols) == 8:
            pressione = float(cols[0])
            pitch_cm = float(cols[1])
            pitch_mult = float(cols[2])

            rho_mod, err_mod = map(float, cols[3].split('+/-'))
            rho_d_low, err_d_low = map(float, cols[4].split('+/-'))
            rho_d_high, err_d_high = map(float, cols[5].split('+/-'))
            delta_rho, err_rho = map(float, cols[6].split('+/-'))
            k_max, sigma_k = map(float, cols[7].split('+/-'))

            data.append([
                pressione, pitch_cm, pitch_mult,
                rho_mod, err_mod,
                rho_d_low, err_d_low,
                rho_d_high, err_d_high,
                delta_rho, err_rho,
                k_max, sigma_k
            ])

    columns = [
        'Pressione_atm', 'Pitch_cm', 'Pitch',
        'moderator_pcm', 'err_moderator_pcm',
        'doppler_low_pcm', 'err_doppler_low_pcm',
        'doppler_high_pcm', 'err_doppler_high_pcm',
        'Delta_rho_pcm', 'err_rho_pcm',
        'k_max', 'sigma_k'
    ]
    return pd.DataFrame(data, columns=columns)


def parse_result_auto(filename):
    data = []
    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            if (
                not line or line.startswith('-') or line.startswith('=')
                or 'intensità' in line or 'Arricchimento' in line
                or 'Target' in line or 'Settings' in line or 'Pres [Pa]' in line
            ):
                continue

            cols = line.split()
            if len(cols) == 12:
                try:
                    data.append(list(map(float, cols)))
                except ValueError:
                    continue

    columns = [
        'Pres_Pa', 'Pitch_cm', 'Perc_water', 'arricchimento_max',
        'arricchimento_min', 'T_water_K', 'T_fuel_K', 'k_eff',
        'std_dev', 'k_max', 'k_max_std', 'compatibility'
    ]
    return pd.DataFrame(data, columns=columns)


def parse_result_final_existing(filename, idx_kmax=None, pitch_val=None):
    """Restituisce l'insieme di a_ext (%) già salvati in result_final.txt
    (opzionalmente filtrati per blocco IDX_KMAX e/o Pitch)."""
    existing = set()
    if not os.path.exists(filename):
        return existing

    current_idx = None
    with open(filename, 'r', encoding='utf-8') as file:
        for raw in file:
            line = raw.strip()
            if 'SINGOLO K_MAX' in line and 'idx=' in line:
                try:
                    part = line.split('idx=', 1)[1]
                    current_idx = int(''.join(ch for ch in part.split(',')[0] if ch.isdigit()))
                except Exception:
                    current_idx = None
                continue

            if not line or line.startswith('-') or line.startswith('=') or 'Pres [Atm]' in line:
                continue

            cols = line.split()
            if len(cols) == 12:
                try:
                    vals = [float(x) for x in cols]
                except ValueError:
                    continue

                row_pitch = vals[1]
                row_a_ext_pct = vals[4]

                if idx_kmax is not None and current_idx is not None and current_idx != idx_kmax:
                    continue
                if pitch_val is not None and not np.isclose(row_pitch, pitch_val, atol=1e-3):
                    continue

                existing.add(round(row_a_ext_pct, 2))

    return existing


def mod_log(x, k0, b, c):
    return k0 + b * np.log1p(c * x)


def predict_a_int(xs, ys, stds, k_target, low, high, c_init=50.0):
    """Predice a_int via log a 2 punti (c fissato) o fit log pesato (>= 3 punti),
    vincolato al bracket (low, high) con fallback a bisezione."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    stds = np.clip(np.asarray(stds, dtype=float), 1e-6, None)
    midpoint = 0.5 * (low + high)

    if len(xs) == 2:
        l0, l1 = np.log1p(c_init * xs[0]), np.log1p(c_init * xs[1])
        if not np.isclose(l1, l0):
            b = (ys[1] - ys[0]) / (l1 - l0)
            k0 = ys[0] - b * l0
            if not np.isclose(b, 0.0):
                arg = (k_target - k0) / b
                if -20.0 < arg < 50.0:
                    x_pred = float(np.expm1(arg) / c_init)
                    if np.isfinite(x_pred) and low < x_pred < high:
                        return x_pred, "log-2pt"
        return midpoint, "bisezione"

    try:
        popt, _ = curve_fit(
            mod_log, xs, ys,
            sigma=stds, absolute_sigma=True,
            p0=[float(ys.min()), 0.15, c_init],
            bounds=([-5.0, 1e-6, 1e-2], [5.0, 10.0, 1e6]),
            maxfev=20000
        )
        k0, b, c = popt
        arg = (k_target - k0) / b
        if -20.0 < arg < 50.0:
            x_pred = float(np.expm1(arg) / c)
            already_tested = any(np.isclose(x_pred, x_old, atol=1e-5) for x_old in xs)
            if np.isfinite(x_pred) and low < x_pred < high and not already_tested:
                return x_pred, "log"
    except Exception:
        pass

    return midpoint, "bisezione"


def run_auto(notebook_in, m, p, w, idx_kmax, a_int_val, a_ext_val, is_first_flag):
    res_path = 'result_auto.txt'
    mtime_before = os.stat(res_path).st_mtime_ns if os.path.exists(res_path) else None

    pm.execute_notebook(
        notebook_in,
        os.devnull,
        parameters=dict(
            moltiplicatore=m,
            pressione=p,
            water_perc=w,
            enrich_int=a_int_val,
            enrich_ext=a_ext_val,
            is_first_run=is_first_flag,
            iter=idx_kmax
        )
    )

    if not os.path.exists(res_path):
        raise RuntimeError(f"{res_path} non creato da {notebook_in}")
    if mtime_before is not None and os.stat(res_path).st_mtime_ns == mtime_before:
        raise RuntimeError(f"{res_path} non aggiornato (a_int={a_int_val}, a_ext={a_ext_val})")

    df_res = parse_result_auto(res_path)
    if df_res.empty:
        raise RuntimeError(f"Nessuna riga valida in {res_path}")

    row = df_res.iloc[-1]
    return (
        row['k_eff'], row['std_dev'],
        row['T_water_K'], row['T_fuel_K'],
        row['compatibility']
    )


def format_line(p, m, w, a_int_val, a_ext_val, T_w, T_f, k_val, std_k_val, k_auto, std_k_auto, sigma):
    return (
        f"{p:<12.0f} {m:<15.3f} {w:<12.2f} "
        f"{a_int_val*100:<12.2f} {a_ext_val*100:<12.0f} "
        f"{T_w:<12.0f} {T_f:<12.0f} "
        f"{k_val:<12.5f} {std_k_val:<12.5f} "
        f"{k_auto:<12.5f} {std_k_auto:<12.5f} {sigma:<12.5f}\n"
    )


# --- Configurazione singolo k_max ---
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
IDX_KMAX = 4  # corrisponde a 0.7 nel pitch
kmax_path = BASE_DIR.parent / 'k_max' / 'k_max.txt'
notebook_in = str(BASE_DIR / 'auto.ipynb')
output_file = str(BASE_DIR / "result_final.txt")

SKIP_EXISTING_EXT = True

w = 0.15
a_ext = 0.01          # parte dall'1% esterno
ARR_EXT_MAX = 0.1    # fino al 10% esterno
a_int_min = 0
a_int_max = 1

tol_k = 0.00015       # 15 pcm
tol_a_int = 0.0001    # sensibilità 0.01%
max_fit_iters = 6
is_first = True

df_kmax = parse_kmax_file(str(kmax_path))
if not (0 <= IDX_KMAX < len(df_kmax)):
    raise IndexError(f"IDX_KMAX={IDX_KMAX} fuori range per {kmax_path} (len={len(df_kmax)})")

k = float(df_kmax['k_max'].iloc[IDX_KMAX])
std_k_max = float(df_kmax['sigma_k'].iloc[IDX_KMAX])
m = float(df_kmax['Pitch'].iloc[IDX_KMAX])
p = float(df_kmax['Pressione_atm'].iloc[IDX_KMAX])

existing_exts = parse_result_final_existing(output_file, idx_kmax=IDX_KMAX, pitch_val=m) if SKIP_EXISTING_EXT else set()
if existing_exts:
    print(f"[INFO] Già presenti in {output_file} per Pitch={m:.3f} (idx={IDX_KMAX}): {sorted(existing_exts)}")

timestamp = datetime.now().strftime("\n\n------ SIMULAZIONE DEL %d/%m/%Y ALLE ORE %H:%M ------\n")
with open(output_file, "a", encoding="utf-8") as f_out:
    f_out.write(timestamp)
    f_out.write(f"=== SINGOLO K_MAX (idx={IDX_KMAX}, k_max={k:.5f} +/- {std_k_max:.5f}) ===\n")
    f_out.write(
        f"{'Pres [Atm]':<12} {'moltiplicatore':<15} {'PERC_water':<12} "
        f"{'Arricch. INT':<12} {'Arricch. EXT':<12} {'T_WATER [K]':<12} "
        f"{'T_FUEL [K]':<12} {'K_max':<12} {'std_k_max':<12} "
        f"{'K_auto':<12} {'std_k_auto':<12} {'Compatibilità':<12}\n"
    )

solutions_found = 0

while a_ext <= ARR_EXT_MAX + 1e-9:
    a_ext_pct = round(a_ext * 100.0, 2)

    if SKIP_EXISTING_EXT and a_ext_pct in existing_exts:
        print(f"[SKIP] a_ext={a_ext_pct:.0f}% già presente in {output_file}.")
        a_ext = round(a_ext + 0.01, 2)
        continue

    low, high = a_int_min, a_int_max
    xs, ys, stds = [], [], []
    prev_a_int = None
    best_delta_k = np.inf
    best_line = ""
    current_line = ""
    converged = False

    # 1. Check estremo inferiore
    print(f"\n[CHECK MIN] a_ext={a_ext*100:.0f}%, a_int={a_int_min*100:.2f}% ...")
    k_min, std_min, Tw, Tf, sig_min = run_auto(notebook_in, m, p, w, IDX_KMAX, a_int_min, a_ext, is_first)
    is_first = False

    delta_min = abs(k - k_min)
    current_line = format_line(p, m, w, a_int_min, a_ext, Tw, Tf, k, std_k_max, k_min, std_min, sig_min)
    if delta_min <= tol_k and k_min < 1.0:
        with open(output_file, "a", encoding="utf-8") as f_out:
            f_out.write(current_line)
        existing_exts.add(a_ext_pct)
        solutions_found += 1
        print(f"-> CONVERGENZA SU MIN per a_ext={a_ext*100:.0f}%.")
        a_ext = round(a_ext + 0.01, 2)
        continue

    if k_min > k + max(tol_k, std_min):
        print(f"-> SCARTATA a_ext={a_ext*100:.0f}%: già a a_int_min k={k_min:.5f} > k_max={k:.5f}")
        a_ext = round(a_ext + 0.01, 2)
        continue

    xs.append(a_int_min); ys.append(k_min); stds.append(std_min)
    if delta_min < best_delta_k and k_min < 1.0:
        best_delta_k, best_line = delta_min, current_line

    # 2. Check estremo superiore
    print(f"[CHECK MAX] a_ext={a_ext*100:.0f}%, a_int={a_int_max*100:.2f}% ...")
    k_max_test, std_max_test, Tw, Tf, sig_max_test = run_auto(notebook_in, m, p, w, IDX_KMAX, a_int_max, a_ext, is_first)

    delta_max = abs(k - k_max_test)
    current_line = format_line(p, m, w, a_int_max, a_ext, Tw, Tf, k, std_k_max, k_max_test, std_max_test, sig_max_test)
    if delta_max <= tol_k and k_max_test < 1.0:
        with open(output_file, "a", encoding="utf-8") as f_out:
            f_out.write(current_line)
        existing_exts.add(a_ext_pct)
        solutions_found += 1
        print(f"-> CONVERGENZA SU MAX per a_ext={a_ext*100:.0f}%.")
        a_ext = round(a_ext + 0.01, 2)
        continue

    if k_max_test < k - max(tol_k, std_max_test):
        print(f"-> SCARTATA a_ext={a_ext*100:.0f}%: già a a_int_max k={k_max_test:.5f} < k_max={k:.5f}")
        a_ext = round(a_ext + 0.01, 2)
        continue

    xs.append(a_int_max); ys.append(k_max_test); stds.append(std_max_test)
    if delta_max < best_delta_k and k_max_test < 1.0:
        best_delta_k, best_line = delta_max, current_line

    # 3. Fit logaritmico iterativo con schermo anti-oscillazione (0.01%)
    for iter_count in range(max_fit_iters):
        a_int_raw, metodo = predict_a_int(xs, ys, stds, k, low, high)
        a_int = float(np.clip(round(a_int_raw, 4), low, high))

        if prev_a_int is not None and abs(a_int - prev_a_int) < tol_a_int:
            print(f"-> STOP FIT (schermo 0.01%): variazione a_int < {tol_a_int*100:.2f}% (a_int={a_int*100:.2f}%).")
            break

        already_done = any(np.isclose(a_int, x_old, atol=1e-5) for x_old in xs)
        if already_done:
            print(f"-> STOP FIT (schermo 0.01%): a_int={a_int*100:.2f}% già simulato.")
            break

        prev_a_int = a_int
        print(
            f"[FIT-{metodo.upper()}] iter={iter_count+1}/{max_fit_iters} "
            f"({len(xs)} pt, [{low*100:.2f}%, {high*100:.2f}%]): "
            f"a_ext={a_ext*100:.0f}%, a_int={a_int*100:.2f}%"
        )

        k_auto, std_k_auto, T_water, T_fuel, sigma = run_auto(notebook_in, m, p, w, IDX_KMAX, a_int, a_ext, is_first)
        xs.append(a_int); ys.append(k_auto); stds.append(std_k_auto)

        if k_auto < k:
            low = max(low, a_int) if a_int < high else a_int_min
        else:
            high = min(high, a_int) if a_int > low else a_int_max

        delta_k_abs = abs(k - k_auto)
        current_line = format_line(p, m, w, a_int, a_ext, T_water, T_fuel, k, std_k_max, k_auto, std_k_auto, sigma)

        if delta_k_abs < best_delta_k and k_auto < 1.0:
            best_delta_k, best_line = delta_k_abs, current_line

        if delta_k_abs <= tol_k and k_auto < 1.0:
            converged = True
            break

    line_to_write = best_line if best_line else current_line
    if line_to_write:
        with open(output_file, "a", encoding="utf-8") as f_out:
            f_out.write(line_to_write)
        existing_exts.add(a_ext_pct)
        solutions_found += 1

    if not converged:
        print(f"-> ATTENZIONE: a_ext={a_ext*100:.0f}% non entro {tol_k*1e5:.0f} pcm; salvato miglior scarto={best_delta_k:.5f}.")

    a_ext = round(a_ext + 0.01, 2)

if solutions_found == 0:
    print(f"-> NESSUNA nuova soluzione trovata per IDX_KMAX={IDX_KMAX} in [1%, {ARR_EXT_MAX*100:.0f}%].")

# Rimozione mirata dei soli file temporanei generati (preservando geometry/materials/settings.xml)
for pattern in ("statepoint*.h5", "summary.h5", "tallies.out", "*.png"):
    for p_tmp in BASE_DIR.glob(pattern):
        try:
            p_tmp.unlink()
        except OSError:
            pass