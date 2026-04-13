import argparse
import os
import random
from pathlib import Path
from scipy.stats import gaussian_kde
from scipy.optimize import bisect

import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import pyloudnorm as pyln
import soundfile as sf

SEED = 1234

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default="./Libri2Mix",
                    help='Путь к датасету')

loudness_filename = "4_loudness_list.txt"


def get_loudness(wav_path):
    wav_data, sr = sf.read(wav_path)
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(wav_data)
    return loudness

# Функция для поиска медианы
def get_kde_percentile(kde, x_min, x_max, percentile, tol=1e-3):
    def cdf_minus_half(x):
        val = kde.integrate_box_1d(x_min, x)
        return val - percentile
    return bisect(cdf_minus_half, x_min, x_max, xtol=tol)

def show_plot(values_dict: dict, savepath):

    legend = [key for key in values_dict.keys()]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlabel("LUFS")
    ax.set_ylabel("Плотность вероятности")
    ax.set_title("Распределение громкости смесей")

    kde = None
    for key, values_list in values_dict.items():

        arr = np.asarray(values_list, dtype=float)

        # --- Гистограмма (плотность) и вычисление вероятностей по бинам ---

        '''density_vals, bin_edges, patches = ax.hist(arr, bins=6, density=True, alpha=0.4, edgecolor='black')
        bin_widths = np.diff(bin_edges)
        prob_per_bin = density_vals * bin_widths  # вероятность попасть в каждый бин
    
        # подписи и таблица в консоль
        for i, (left, right, p) in enumerate(zip(bin_edges[:-1], bin_edges[1:], prob_per_bin)):
            mid = 0.5 * (left + right)
            ax.text(mid, density_vals[i] + 0.02 * max(density_vals), f"{p:.2%}", ha='center', va='bottom', fontsize=8)'''

        kde = gaussian_kde(arr)
        xs = np.linspace(arr.min() - 0.05 * np.ptp(arr),
                         arr.max() + 0.05 * np.ptp(arr),
                         400)
        ax.plot(xs, kde(xs), linewidth=2)

        std_direct = np.std(values_list)
        min_val = min(values_list)
        max_val = max(values_list)
        median = np.median(values_list)
        P25, P75 = np.percentile(values_list, [25, 75])
        mean = np.mean(values_list)

        print(f"Датасет {key}")
        print(f"Минимум = {min_val:.2f}")
        print(f"25% перцентиль = {P25:.2f}")
        print(f"Медиана = {median:.2f}")
        print(f"75% перцентиль = {P75:.2f}")
        print(f"Максимум = {max_val:.2f}")
        print(f"Матожидание = {mean:.2f}")
        print(f"Стандартное отклонение = {std_direct:.2f}")
        print("")

    ax.legend(legend)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=500, bbox_inches="tight")
    plt.show()

    return kde


def read_file_loudness(filename):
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

def write_file_loudness(loudness_list, dataset, rewrite=False):
    loudness_list = sorted(loudness_list)
    if rewrite:
        mode = "w"
    else:
        mode = "a"

    with open(loudness_filename, mode) as f:
        f.write(f"Dataset: {dataset}\n")
        for el in loudness_list:
            f.write(str(el) + "\n")
        f.write("\n")

'''
Выводит данные на график из файла loudness_list.txt
'''
def print_res():
    print("\n\n==================Результат==================")
    loudness_dict = read_file_loudness(loudness_filename)
    show_plot(loudness_dict, savepath="4_mix_loudness_plot.png")

def get_files_list1(root):
    files = list(root.rglob("mix.wav"))
    return files

def get_files_list2(root, dataset):
    path_dict = {"librimix": Path("wav16k/min"), "lombardgrid": Path("wav16k/min"), "lrs2mix": Path("audio/wav16k/min"),
                 "dns2mix": Path("./")}
    subsets_dict = {"librimix": ["train-360", "train-100", "dev", "test"],
                    "lombardgrid": ["l_cv", "l_tr", "l_tt", "p_cv", "p_tr", "p_tt"],
                    "lrs2mix": ["cv", "tr", "tt"],
                    "dns2mix": ["Train", "Dev", "Test"]}
    splits_path = {"librimix": ["mix_both"],
                   "lombardgrid": ["mix"],
                   "lrs2mix": ["mix"],
                   "dns2mix": ["mix"]}

    path = path_dict[dataset.lower()]
    subsets = subsets_dict[dataset.lower()]
    splits = splits_path[dataset.lower()]

    root = Path(str(os.path.join(root, path)))

    mix_list = []
    for subset in subsets:
        for split in splits:
            for el in Path(os.path.join(root, subset, split)).rglob("*.wav"):
                mix_list.append(el)
    return mix_list

def process_dataset(root_path, dataset, rewrite=False):
    dataset_dict = {1: ["echoset"], 2: ["librimix", "lombardgrid", "lrs2mix", "dns2mix"]}

    loudness_list = []
    files = []

    print("Идет чтение данных...")
    if dataset.lower() in dataset_dict[1]:
        files = get_files_list1(root_path)
    elif dataset.lower() in dataset_dict[2]:
        files = get_files_list2(root_path, dataset)
    print("Обработка...")

    random.seed(SEED)
    random.shuffle(files)
    files = files[:160_000]
    for wav_path in tqdm(files, desc="Вычисление громкости смесей", unit="file"):
        try:
            lufs = get_loudness(wav_path)
            if lufs != float('-inf'):
                loudness_list.append(lufs)
        except Exception as e:
            print(e)

    if rewrite:
        print(f"Перезаписываем {loudness_filename}...")
    write_file_loudness(loudness_list, dataset, rewrite=rewrite)
    print(f"Данные о громкости {dataset} записаны в {loudness_filename}")

def main(args):
    root = Path(args.root_path)

    process_dataset(root, "LibriMix")

    print_res()




# пример использования
if __name__ == "__main__":
    args = parser.parse_args()
    main(args)