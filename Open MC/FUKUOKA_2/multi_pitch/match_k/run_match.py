import os
from datetime import datetime
import numpy as np
import pandas as pd
import papermill as pm
from scipy.optimize import curve_fit


def parse_kmax_file(filename):
    data = []
    with open(filename, 'r') as file:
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
    with open(filename, 'r') as file:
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


def mod_log(x, k0, b, c):
    return k0 + b * np.log1p(c * x)


def predict_a_int(xs, ys, stds, k_target, low, high, c_init=50.0):
    """Predice a_int via log a 2 punti (c fissato) o fit log pesato (>= 3 punti),
    vincolato al bracket dinamico (low, high) con fallback a bisezione."""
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


def run_auto(notebook_in, m, p, w, i, a_int_val, a_ext_val, is_first_flag):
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
            iter=i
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


def format_line(p, m, w, a_int_val, a_ext_val, T_w, T_f, k, std_k_max, k_auto, std_k_auto, sigma):
    return (
        f"{p:<12.0f} {m:<15.3f} {w:<12.2f} "
        f"{a_int_val*100:<12.2f} {a_ext_val*100:<12.0f} "
        f"{T_w:<12.0f} {T_f:<12.0f} "
        f"{k:<12.5f} {std_k_max:<12.5f} "
        f"{k_auto:<12.5f} {std_k_auto:<12.5f} {sigma:<12.5f}\n"
    )


# --- Configurazione principale ---
is_first = True
notebook_in = 'auto.ipynb'
output_file = "result_final.txt"
tol_k = 0.00015       # 15 pcm
tol_a_int = 0.0001    # 0.01% di risoluzione su a_int
max_fit_iters = 10
ARR_EXT_MIN = 0.04
ARR_EXT_MAX = 0.06
a_int_min = 0.0       # usa 0.001 se auto.ipynb non gestisce U235 = 0.0
a_int_max = 1.0
w = 0.15

timestamp = datetime.now().strftime("\n\n------ SIMULAZIONE DEL %d/%m/%Y ALLE ORE %H:%M ------\n")
with open(output_file, "a") as f_out:
    f_out.write(timestamp)
    f_out.write("=== PARAMETRI DI SIMULAZIONE ===\n")
    f_out.write(
        f"{'Pres [Atm]':<12} {'moltiplicatore':<15} {'PERC_water':<12} "
        f"{'Arricch. INT':<12} {'Arricch. EXT':<12} {'T_WATER [K]':<12} "
        f"{'T_FUEL [K]':<12} {'K_max':<12} {'std_k_max':<12} "
        f"{'K_auto':<12} {'std_k_auto':<12} {'Compatibilità':<12}\n"
    )

df_kmax = parse_kmax_file('../k_max/k_max.txt')

for i in range(len(df_kmax)):
    k = df_kmax['k_max'].iloc[i]
    std_k_max = df_kmax['sigma_k'].iloc[i]
    m = df_kmax['Pitch'].iloc[i]
    p = df_kmax['Pressione_atm'].iloc[i]

    a_ext = 0.05
    visited_a_ext = set()

    while ARR_EXT_MIN <= a_ext <= ARR_EXT_MAX:
        if a_ext in visited_a_ext:
            print(
                f"-> STOP (m={m:.3f}): oscillazione rilevata su a_ext={a_ext*100:.0f}% "
                f"(k={k:.5f} nel gap tra due valori adiacenti di a_ext)."
            )
            break
        visited_a_ext.add(a_ext)

        xs, ys, stds = [], [], []
        low, high = a_int_min, a_int_max
        prev_a_int = None
        best_delta_k = np.inf
        best_line = ""
        current_line = ""
        converged = False

        # --- 1. CHECK ESTREMO INFERIORE (a_int = 0%) ---
        print(f"\n[CHECK MIN] m={m:.3f}, a_int={a_int_min*100:.2f}%, a_ext={a_ext*100:.0f}% ...")
        k_min, std_min, Tw, Tf, sig_min = run_auto(notebook_in, m, p, w, i, a_int_min, a_ext, is_first)
        is_first = False

        delta_k_abs = abs(k - k_min)
        current_line = format_line(p, m, w, a_int_min, a_ext, Tw, Tf, k, std_k_max, k_min, std_min, sig_min)
        if delta_k_abs <= tol_k and k_min < 1.0:
            with open(output_file, "a") as f_out:
                f_out.write(current_line)
            converged = True
            break

        if k_min > k + max(tol_k, std_min):
            print(f"-> SCARTATA a_ext={a_ext*100:.0f}%: a_int=0% dà k={k_min:.5f} > k_max={k:.5f}")
            a_ext = round(a_ext - 0.01, 2)
            continue

        xs.append(a_int_min); ys.append(k_min); stds.append(std_min)
        if delta_k_abs < best_delta_k and k_min < 1.0:
            best_delta_k, best_line = delta_k_abs, current_line

        # --- 2. CHECK ESTREMO SUPERIORE (a_int = 100%) ---
        print(f"[CHECK MAX] m={m:.3f}, a_int={a_int_max*100:.2f}%, a_ext={a_ext*100:.0f}% ...")
        k_max_test, std_max_test, Tw, Tf, sig_max_test = run_auto(notebook_in, m, p, w, i, a_int_max, a_ext, is_first)

        delta_k_abs = abs(k - k_max_test)
        current_line = format_line(p, m, w, a_int_max, a_ext, Tw, Tf, k, std_k_max, k_max_test, std_max_test, sig_max_test)
        if delta_k_abs <= tol_k and k_max_test < 1.0:
            with open(output_file, "a") as f_out:
                f_out.write(current_line)
            converged = True
            break

        if k_max_test < k - max(tol_k, std_max_test):
            print(f"-> SCARTATA a_ext={a_ext*100:.0f}%: a_int=100% dà k={k_max_test:.5f} < k_max={k:.5f}")
            a_ext = round(a_ext + 0.01, 2)
            continue

        xs.append(a_int_max); ys.append(k_max_test); stds.append(std_max_test)
        if delta_k_abs < best_delta_k and k_max_test < 1.0:
            best_delta_k, best_line = delta_k_abs, current_line

        # --- 3. INTERPOLAZIONE LOGARITMICA ITERATIVA ---
        for iter_count in range(max_fit_iters):
            a_int, metodo = predict_a_int(xs, ys, stds, k, low, high)
            a_int = float(np.clip(round(a_int, 4), low, high))

            if prev_a_int is not None and abs(a_int - prev_a_int) < tol_a_int:
                print(
                    f"-> STOP FIT: variazione a_int < {tol_a_int*100:.2f}% "
                    f"(rumore MC dominante, ultimo a_int={a_int*100:.2f}%)."
                )
                break
            prev_a_int = a_int

            print(
                f"[FIT-{metodo.upper()}] iter={iter_count+1}/{max_fit_iters} "
                f"({len(xs)} pt, [{low*100:.2f}%, {high*100:.2f}%]): "
                f"m={m:.3f}, a_int={a_int*100:.2f}%, a_ext={a_ext*100:.0f}% ..."
            )

            k_auto, std_k_auto, T_water, T_fuel, sigma = run_auto(notebook_in, m, p, w, i, a_int, a_ext, is_first)
            xs.append(a_int); ys.append(k_auto); stds.append(std_k_auto)

            if k_auto < k:
                if a_int < high:
                    low = max(low, a_int)
                else:
                    low, high = a_int_min, a_int_max
            else:
                if a_int > low:
                    high = min(high, a_int)
                else:
                    low, high = a_int_min, a_int_max

            delta_k_abs = abs(k - k_auto)
            current_line = format_line(p, m, w, a_int, a_ext, T_water, T_fuel, k, std_k_max, k_auto, std_k_auto, sigma)

            if delta_k_abs < best_delta_k and k_auto < 1.0:
                best_delta_k, best_line = delta_k_abs, current_line

            if delta_k_abs <= tol_k and k_auto < 1.0:
                converged = True
                with open(output_file, "a") as f_out:
                    f_out.write(current_line)
                break

        if not converged:
            print(
                f"-> ATTENZIONE: fit non ha raggiunto tol_k per a_ext={a_ext*100:.0f}%. "
                f"Miglior scarto = {best_delta_k:.5f}"
            )
            with open(output_file, "a") as f_out:
                f_out.write(best_line if best_line else current_line)

        break
    else:
        print(
            f"-> STOP (m={m:.3f}): k_max={k:.5f} non raggiungibile per "
            f"a_ext in [{ARR_EXT_MIN*100:.0f}%, {ARR_EXT_MAX*100:.0f}%]."
        )

os.system("rm *.h5 *.xml *.out *.png 2>/dev/null")