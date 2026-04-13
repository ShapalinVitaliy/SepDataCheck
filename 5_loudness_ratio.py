import argparse
import os
import random
from pathlib import Path
import numpy as np
import soundfile as sf
import pyloudnorm as pyln

from matplotlib import pyplot as plt
from scipy.optimize import bisect
from scipy.stats import gaussian_kde
from tqdm import tqdm


SEED = 1234

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default="./Libri2Mix",
                    help='Путь к датасету')

data_filename = "5_loudness_ratio_list.txt"


def get_loudness(wav_path):
    wav_data, sr = sf.read(wav_path)
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(wav_data)
    return loudness


# Функция для поиска медианы
def get_kde_median(kde, x_min, x_max, tol=1e-3):
    def cdf_minus_half(x):
        val = kde.integrate_box_1d(x_min, x)
        return val - 0.5

    return bisect(cdf_minus_half, x_min, x_max, xtol=tol)


def show_plot(values_dict: dict, savepath=None):
    legend = [key for key in values_dict.keys()]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlabel("LUFS")
    ax.set_ylabel("Плотность вероятности")
    ax.set_title("Отношение громкостей двух источников")

    kde = None
    for key, values_list in values_dict.items():

        arr = np.asarray(values_list, dtype=float)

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


def read_file_ratio(filename):
    loudness_dict = {}
    with open(filename, "r") as f:
        while True:
            line = f.readline()
            if line == "":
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

def write_file_ratio(loudness_list, dataset, rewrite=False):
    loudness_list = sorted(loudness_list)
    if rewrite:
        mode = "w"
    else:
        mode = "a"

    with open(data_filename , mode) as f:
        f.write(f"Dataset: {dataset}\n")
        for el in loudness_list:
            f.write(str(el) + "\n")
        f.write("\n")





def print_res():
    """
    Выводит данные на график из файла loudness_ratio_list.txt
    """
    print("\n\n==================Результат==================")
    loudness_dict = read_file_ratio(data_filename)
    show_plot(loudness_dict, savepath="5_loudness_ratio_plot.png")

def get_pairs1(root):
    source_pairs = []

    for dirpath, dirnames, filenames in os.walk(root):
        # сделаем регистронезависимый поиск, но сохраним оригинальные имена
        if 'spk1_reverb.wav' in filenames and 'spk2_reverb.wav' in filenames:
            s1 = Path(dirpath) / 'spk1_reverb.wav'
            s2 = Path(dirpath) / 'spk2_reverb.wav'
            source_pairs.append((s1, s2))

    return source_pairs

def get_pairs2(root, dataset):
    path_dict = {"librimix": Path("wav16k/min"), "lombardgrid": Path("wav16k/min"), "lrs2mix": Path("audio/wav16k/min"),
                 "dns2mix": Path("./")}
    subsets_dict = {"librimix": ["train-360", "train-100", "dev", "test"],
                    "lombardgrid": ["l_cv", "l_tr", "l_tt", "p_cv", "p_tr", "p_tt"],
                    "lrs2mix": ["cv", "tr", "tt"],
                    "dns2mix": ["Train", "Dev", "Test"]}
    splits_path = {"librimix": ["s1", "s2"],
                   "lombardgrid": ["s1", "s2"],
                   "lrs2mix": ["s1", "s2"],
                   "dns2mix": ["s1", "s2"]}

    path = path_dict[dataset.lower()]
    subsets = subsets_dict[dataset.lower()]
    splits = splits_path[dataset.lower()]

    root = Path(str(os.path.join(root, path)))

    pairs = []

    for subset in subsets:
        s1_dir = root / Path(subset) / splits[0]
        s2_dir = root / Path(subset) / splits[1]
        if not (s1_dir.exists() and s2_dir.exists()):
            # пропустить split если структура не соответствует
            continue
        # карты: ключ -> Path
        s1_map = {p.stem: p for p in s1_dir.glob("*.wav")}
        s2_map = {p.stem: p for p in s2_dir.glob("*.wav")}

        all_keys = set(s1_map) | set(s2_map)
        for key in sorted(all_keys):
            p1 = s1_map.get(key)
            p2 = s2_map.get(key)
            if p1 and p2:
                pairs.append([str(p1), str(p2)])
    return pairs

def process_dataset(root_path, dataset, rewrite=False):
    """
    Параметр rewrite нужен для первой записи, если нужно перезаписать файл
    """
    dataset_dict = {1: ["echoset"], 2: ["librimix", "lombardgrid", "lrs2mix", "dns2mix"]}
    source_pairs = []
    ratio_list = []

    print("Идет чтение данных...")
    if dataset.lower() in dataset_dict[1]:
        source_pairs = get_pairs1(root_path)
    elif dataset.lower() in dataset_dict[2]:
        source_pairs = get_pairs2(root_path, dataset)
    print("Обработка...")

    random.seed(SEED)
    random.shuffle(source_pairs)
    source_pairs = source_pairs[:160_000]
    for pairs in tqdm(source_pairs, desc="Вычисление отношения громкостей", unit="mixes"):
        try:
            lufs_1 = get_loudness(pairs[0])
            lufs_2 = get_loudness(pairs[1])
            if lufs_1 != float('-inf') and lufs_2 != float('-inf'):
                ratio_list.append(abs(lufs_1 - lufs_2))
        except Exception as e:
            print(e)
    ratio_list = sorted(ratio_list)

    if rewrite:
        print(f"Перезаписываем {data_filename}...")
    write_file_ratio(ratio_list, dataset, rewrite=rewrite)
    print(f"Данные об отношении громкостей {dataset} записаны в {data_filename}")


def main(args):
    root = Path(args.root_path)

    process_dataset(root, "LibriMix", rewrite=True)

    print_res()

if __name__ == "__main__":
    args = parser.parse_args()
    main(args)