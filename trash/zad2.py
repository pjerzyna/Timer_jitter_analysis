import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("logs/log_9.csv")

# timer 1 (300 us)
t = df[df["timer_id"] == 1].reset_index(drop=True)
period_us = t["now_us"].astype(float)

# oś czasu w sekundach
time_s = period_us.cumsum() / 1e6

plt.figure(figsize=(5.2, 4))
plt.plot(time_s, period_us, linewidth=1)
plt.xlabel("Time [s]")
plt.ylabel("Period [us]")
plt.title("Timer 300 us -  fluktuacje")
plt.ylim(270, 330)
plt.grid(True, linestyle=":", linewidth=0.7)
plt.tight_layout()
plt.show()
