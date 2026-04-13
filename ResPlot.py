from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.gridspec import GridSpec
from matplotlib.axes import Axes  # добавь импор

def read_file(filename):
    loudness_dict = {}
    with open(filename, "r") as f:
        while True:
            line = f.readline()
            if line == (""):
                break

            title = line
            title = title.rstrip("\r\n")
            key = title.replace("Dataset: ", "")

            while True:
                line = f.readline()
                if ("Dataset" in line) or (line == "\n"):
                    break
                loudness_dict.setdefault(key, []).append(float(line.rstrip("\r\n")))
    return loudness_dict

def make_plot(ax: Axes, values_dict: dict, title="title", x_name="x_name", y_name="y_name"):
    """Рисует на переданном ax и возвращает его."""
    legend = list(values_dict.keys())

    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(title)

    for key, values_list in values_dict.items():
        if key == "DNS2Mix":
            continue

        arr = np.asarray(values_list, dtype=float)
        kde = gaussian_kde(arr)
        xs = np.linspace(arr.min() - 0.05 * np.ptp(arr),
                         arr.max() + 0.05 * np.ptp(arr),
                         400)
        ax.plot(xs, kde(xs), linewidth=2)

    ax.legend(legend)
    return ax




loudness_dict = read_file("4_loudness_list.txt")
loudness_ratio = read_file("5_loudness_ratio_list.txt")
mix_noise_ratio = read_file("6_mix_noise_ratio_list.txt")
speech_percent = read_file("7_speech_percent.txt")
overlap_percent = read_file("7_overlap_percent.txt")

fig = plt.figure(figsize=(16, 15))
gs = GridSpec(3, 4, figure=fig)  # сетка 3 строки x 4 колонки

ax1: Axes = fig.add_subplot(gs[0, :2])   # строка 0, колонки 0-1
ax2: Axes = fig.add_subplot(gs[0, 2:])   # строка 0, колонки 2-3
ax3: Axes = fig.add_subplot(gs[1, :2])   # строка 1, колонки 0-1
ax4: Axes = fig.add_subplot(gs[1, 2:])   # строка 1, колонки 2-3
ax5: Axes = fig.add_subplot(gs[2, 1:3])  # строка 2, колонки 1-2 (по центру)

make_plot(ax1, loudness_dict, title="Распределение громкости смесей", x_name="LUFS", y_name="Плотность вероятности")
make_plot(ax2, loudness_ratio, title="Отношение громкостей двух источников", x_name="LUFS", y_name="Плотность вероятности")
make_plot(ax3, mix_noise_ratio, title="Отношение громкости смеси к шуму", x_name="LUFS", y_name="Плотность вероятности")
make_plot(ax4, speech_percent, title="Процент речи в аудио", x_name="Процент", y_name="Плотность вероятности")
make_plot(ax5, overlap_percent, title="Процент перекрытия двух спикеров", x_name="Процент", y_name="Плотность вероятности")

labels = ['(a)', '(b)', '(c)', '(d)', '(e)']
axes = [ax1, ax2, ax3, ax4, ax5]

for ax, label in zip(axes, labels):
    ax.text(0.02, 0.95, label,
            transform=ax.transAxes,  # координаты относительно графика (0-1)
            fontsize=14,
            va='top')  # вертикальное выравнивание

plt.tight_layout()
plt.savefig("Final result.png", dpi=500, bbox_inches="tight")
#plt.show()