"""
Program do analizy danych zebranych W funkcjach zegarów, gdzie logowane były czasy w celu określenia dokładności wejść do zadania zegara.
Zwraca ona wykres fluktuacji zadań czasowych w funkcji czasu oraz fluktuacje zadań czasowych w postaci histogramów.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 1) Wczytanie ---
df = pd.read_csv("logs/log_8.csv")   # timer_id,sample_num,period_cycles,now_us

def periods_us_for_timer(df, tid: int) -> pd.Series:
    """Zwraca okresy [us] dla danego timer_id"""
    t = df[df["timer_id"] == tid].reset_index(drop=True)
    if t.shape[0] < 2:
        return pd.Series(dtype=float)
    return t["now_us"].dropna() # .diff()

def print_stats(name, s: pd.Series):
    if s.empty:
        print(f"{name}: brak danych / za mało próbek")
        return
    stats = {
        "n": int(s.size),
        "mean_us": float(s.mean()),
        "std_us": float(s.std(ddof=1)) if s.size > 1 else 0.0,
        "min_us": float(s.min()),
        "max_us": float(s.max()),
        "median_us": float(s.median()),
        "p99_us": float(s.quantile(0.99)),
    }
    print(name, stats)

# --- 2) Okresy na dany timer ---
per1 = periods_us_for_timer(df, 1)
per2 = periods_us_for_timer(df, 2)
per3 = periods_us_for_timer(df, 3)

# --- 3) Statystyki ---
print_stats("Timer 1", per1)
print_stats("Timer 2", per2)
print_stats("Timer 3", per3)

# --- 4) Histogramy ---
def smart_bins(series: pd.Series, bin_width_us=1, max_bins=200):
    if series.empty:
        return 10
    lo, hi = np.floor(series.min()), np.ceil(series.max())
    
    # kubelki co 1 us
    nb = int(max(1, min(max_bins, (hi - lo) / bin_width_us)))
    if nb < 5: nb = 10
    return np.linspace(lo, hi, nb+1)

def plot_hist(series: pd.Series, tid: int):
    if series.empty:
        return
    bins = smart_bins(series, bin_width_us=1)
    plt.figure(figsize=(5.2, 4))
    plt.hist(series, bins=bins, edgecolor="black")
    plt.xlabel("Okres [us]")
    plt.ylabel("Liczba próbek")
    plt.title(f"Histogram okresu - Timer {tid}")
    plt.grid(True, linestyle=":", linewidth=0.7)
    plt.tight_layout()
    plt.show()

plot_hist(per1, 1)
plot_hist(per2, 2)
plot_hist(per3, 3)

# --- 5) Fluktuacje ---
def plot_period_vs_time(series: pd.Series, tid: int, nominal_us: int, max_time_s: float | None = 1.2, y_pad_us: int = 30):
    s = pd.to_numeric(series.dropna(), errors="coerce").dropna().reset_index(drop=True)
    if s.empty:
        return
    t_s = s.cumsum() / 1e6 

    if max_time_s is not None:
        m = t_s <= max_time_s
        t_s = t_s[m]
        s = s[m]

    # KONWERSJA 
    x = t_s.to_numpy(copy=False)
    y = s.to_numpy(copy=False)

    plt.figure(figsize=(5.2, 4))
    plt.plot(x, y, linewidth=1)
    #plt.stem(x, y, use_line_collection=True)
    plt.xlabel("Time [s]")
    plt.ylabel("Period [µs]")
    plt.title(f"Timer {nominal_us} µs")
    plt.ylim(nominal_us - y_pad_us, nominal_us + y_pad_us)
    if max_time_s is not None:
        plt.xlim(0, max_time_s)
    plt.grid(True, linestyle=":", linewidth=0.7)
    plt.tight_layout()
    plt.show()

plot_period_vs_time(per1, tid=1, nominal_us=300, max_time_s=1.2, y_pad_us=35)
plot_period_vs_time(per2, tid=2, nominal_us=500, max_time_s=1.2, y_pad_us=16)
plot_period_vs_time(per3, tid=3, nominal_us=800, max_time_s=1.2, y_pad_us=2)

# --- 6) Fluktuacje ze szczegółowym powiększeniem ---
def plot_period_vs_time_microscale(series: pd.Series,
                        tid: int,
                        nominal_us: int,
                        max_time_s: float | None = 1.2,
                        y_pad_us: int = 30):
    s = pd.to_numeric(series.dropna(), errors="coerce").dropna().reset_index(drop=True)
    if s.empty:
        return

    # czas skumulowany w sekundach
    t_s = s.cumsum() / 1e6

    if max_time_s is not None:
        m = t_s <= max_time_s
        t_s = t_s[m]
        s = s[m]

    x = t_s.to_numpy(copy=False)
    y = s.to_numpy(copy=False)

    fig, ax = plt.subplots(figsize=(5.2, 4))

    # poziom odniesienia
    ax.axhline(nominal_us, linestyle="--", linewidth=1, alpha=0.7)

    # szpilki od nominału do wartości rzeczywistej
    ax.vlines(x, ymin=nominal_us, ymax=y, linewidth=1)
    # kropki na końcach
    ax.plot(x, y, "o", ms=3)

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Period [µs]")
    ax.set_title(f"Timer {nominal_us} µs")
    ax.set_ylim(nominal_us - y_pad_us, nominal_us + y_pad_us)
    if max_time_s is not None:
        ax.set_xlim(0, max_time_s)
    ax.grid(True, linestyle=":", linewidth=0.7)
    fig.tight_layout()
    plt.show()

plot_period_vs_time_microscale(per1, tid=1, nominal_us=300, max_time_s=0.010, y_pad_us=35)
