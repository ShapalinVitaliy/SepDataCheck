import argparse
import os
import random
from pathlib import Path

import soundfile as sf
import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import bisect
from tqdm import tqdm
from scipy.stats import gaussian_kde

import torch

SEED = 1234

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default="./Libri2Mix",
                    help='Путь к датасету')

speech_percent_filename = "7_speech_percent.txt"
overlap_percent_filename = "7_overlap_percent.txt"

model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    trust_repo=True
)
(get_speech_timestamps, _, read_audio, _, _) = utils


def read_wav(wav_path, target_sr=16000):
    data, sr = sf.read(wav_path, dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    wav = torch.from_numpy(data)
    return wav, sr

def vad_timestamps_and_mask(wav_tensor, sr, model, threshold=0.5):
    """
    wav_tensor: 1D torch.Tensor, sr: int
    returns: speech_timestamps (list of dicts {'start','end'} in samples),
             mask: numpy array of 0/1 with length == wav length
    """
    speech_timestamps = get_speech_timestamps(wav_tensor, model, sampling_rate=sr, threshold=threshold)
    n = wav_tensor.size(0)
    mask = np.zeros(n, dtype=np.int16)
    for seg in speech_timestamps:
        start = int(seg['start'])   # sample index
        end = int(seg['end'])       # sample index (exclusive)
        # safety bounds
        start = max(0, min(n, start))
        end = max(0, min(n, end))
        mask[start:end] = 1
    return speech_timestamps, mask

def get_speech_mask(wav_path):
    try:
        data, sr = read_wav(wav_path, target_sr=16000)
        timestamps, mask = vad_timestamps_and_mask(data, sr, model, threshold=0.5)
        return mask
    except Exception as e:
        print(e)
        return None

def get_speech_percent(mask):
    return 100.0 * mask.mean()

def get_mix_overlap_mask(mask1, mask2):
    a = np.asarray(mask1)
    b = np.asarray(mask2)

    if a.size != b.size:
        n = min(a.size, b.size)
        a = a[:n]
        b = b[:n]

    out = (a & b)
    return out


def write_file(filename, list, dataset, rewrite=False):
    list = sorted(list)
    if rewrite:
        mode = "w"
    else:
        mode = "a"

    with open(filename, mode) as f:
        f.write(f"Dataset: {dataset}\n")
        for el in list:
            f.write(str(el) + "\n")
        f.write("\n")

def read_file(filename):
    data_dict = {}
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
                data_dict.setdefault(key, []).append(float(line.rstrip("\r\n")))
    return data_dict


def get_kde_median(kde, x_min, x_max, tol=1e-3):
    def cdf_minus_half(x):
        val = kde.integrate_box_1d(x_min, x)
        return val - 0.5

    return bisect(cdf_minus_half, x_min, x_max, xtol=tol)

def show_plot(values_dict: dict, title, x, y, savepath=None):
    legend = [key for key in values_dict.keys()]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)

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


def print_res():
    """
    Выводит данные на график из файла loudness_ratio_list.txt
    """
    print("\n\n==================Результат==================")
    print("==================Процент речи==================")
    speech_percent_dict = read_file(speech_percent_filename)
    show_plot(speech_percent_dict, "Процент речи в аудио", "Процент", "Частота", savepath="7_speech_precent_plot.png")

    print("==================Перекрытие==================")
    overlap_percent_dict = read_file(overlap_percent_filename)
    show_plot(overlap_percent_dict, "Процент перекрытия двух спикеров", "Процент", "Частота", savepath="7_speech_overlap_plot.png")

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
    dataset_dict = {1: ["echoset"], 2: ["librimix", "lombardgrid", "lrs2mix", "dns2mix"]}

    source_pairs = []

    source_mask_list = []
    mix_overlap_list = []

    print("Идет чтение данных...")
    if dataset.lower() in dataset_dict[1]:
        source_pairs = get_pairs1(root_path)
    elif dataset.lower() in dataset_dict[2]:
        source_pairs = get_pairs2(root_path, dataset)
    print("Обработка...")

    random.seed(SEED)
    random.shuffle(source_pairs)
    source_pairs = source_pairs[:160_000]
    for pairs in tqdm(source_pairs, desc="Вычисление данных...", unit="mixes"):
        spk1_mask = get_speech_mask(pairs[0])
        spk2_mask = get_speech_mask(pairs[1])

        if spk1_mask is not None:
            source_mask_list.append(get_speech_percent(spk1_mask))

        if spk2_mask is not None:
            source_mask_list.append(get_speech_percent(spk2_mask))

        if (spk1_mask is not None) and (spk2_mask is not None):
            mix_mask = get_mix_overlap_mask(spk1_mask, spk2_mask)
            mix_overlap_list.append(get_speech_percent(mix_mask))


    write_file(speech_percent_filename, source_mask_list, dataset, rewrite=rewrite)
    write_file(overlap_percent_filename, mix_overlap_list, dataset, rewrite=rewrite)
    print(f"Данные о проценте речи в {dataset} записаны в {speech_percent_filename} и {overlap_percent_filename}")

def main(args):
    root = Path(args.root_path)

    process_dataset(root, "LibriMix")

    print_res()


if __name__ == "__main__":
    args = parser.parse_args()
    main(args)


