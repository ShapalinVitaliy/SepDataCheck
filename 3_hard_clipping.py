import argparse
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default="./Libri2Mix",
                    help='Путь к датасету')

SEED = 1234

#def create_log(clip_list, )

def detect_clipping(path,
                    hard_thresh=0.9999,   # порог для "жёсткого" клиппинга
                    min_flat_run=3,       # сколько подряд - считать "плоской вершиной"
                    tol=1e-9):
    try:
        data, sr = sf.read(path, dtype='float32', always_2d=True)  # shape (frames, channels)
        n_frames, n_ch = data.shape
        abs_data = np.abs(data)

        # Жёсткий клиппинг — сэмплы очень близкие к 1.0
        hard_mask = abs_data >= hard_thresh - tol

        # Находим самую длинную подряд идущую "плоскую" последовательность по всем каналам
        longest_run = 0
        for ch in range(n_ch):
            arr = hard_mask[:, ch].astype(np.int8)
            # подсчёт длины подряд идущих единиц
            if arr.any():
                # вычисляем длины серий
                diff = np.diff(np.concatenate(([0], arr, [0])))
                starts = np.where(diff == 1)[0]
                ends = np.where(diff == -1)[0]
                lengths = ends - starts
                longest_run = max(longest_run, int(lengths.max()))

        if longest_run >= min_flat_run:
            clip = "Hard"
        else:
            clip = "None"

        return clip
    except Exception as e:
        print(e)
        return "Error"

def get_files_list1(root):
    sources = {"spk1_reverb.wav", "spk2_reverb.wav"}
    mixes = "mix.wav"

    mix_list = []
    sources_list = []

    print("Выполняется обработка...")
    #files = list(root.rglob("*.wav"))
    for file in root.rglob("*.wav"):
        if file.name in sources:
            sources_list.append(file)
        if file.name in mixes:
            mix_list.append(file)

    return mix_list, sources_list

def get_files_list2(root, dataset):
    path_dict = {"librimix": Path("wav16k/min"), "lombardgrid": Path("wav16k/min"), "lrs2mix": Path("audio/wav16k/min"),
                 "dns2mix": Path("./")}
    subsets_dict = {"librimix": ["train-360", "train-100", "dev", "test"],
                    "lombardgrid": ["l_cv", "l_tr", "l_tt", "p_cv", "p_tr", "p_tt"],
                    "lrs2mix": ["cv", "tr", "tt"],
                    "dns2mix": ["Train", "Dev", "Test"]}
    splits_path = {"librimix": ["s1", "s2", "mix_both"],
                   "lombardgrid": ["s1", "s2", "mix"],
                   "lrs2mix": ["s1", "s2", "mix"],
                   "dns2mix": ["s1", "s2", "mix"]}

    path = path_dict[dataset.lower()]
    subsets = subsets_dict[dataset.lower()]
    splits = splits_path[dataset.lower()]

    root = Path(str(os.path.join(root, path)))

    mix_list = []
    sources_list = []

    for subset in subsets:
        for split in splits:
            for el in Path(os.path.join(root, subset, split)).rglob("*.wav"):
                if splits[0] in split or splits[1] in split:
                    sources_list.append(el)
                elif splits[2] in split:
                    mix_list.append(el)
    return mix_list, sources_list

def main(args):
    root = Path(args.root_path)
    dataset = "LibriMix"
    mix_list, sources_list = [], []
    source_clip_dict = {"Hard": [], "None": []}
    mix_clip_dict = {"Hard": [], "None": []}
    dataset_dict = {1: ["echoset"], 2: ["librimix", "lombardgrid", "lrs2mix", "dns2mix"]}

    print("Идет чтение данных...")
    if dataset.lower() in dataset_dict[1]:
        mix_list, sources_list = get_files_list1(root)
    elif dataset.lower() in dataset_dict[2]:
        mix_list, sources_list = get_files_list2(root, dataset)
    print("Обработка...")

    random.seed(SEED)
    random.shuffle(mix_list)
    random.shuffle(sources_list)
    mix_list = mix_list[:80_000]
    sources_list = sources_list[:160_000]

    print("Проверяем смеси")
    for wav_path in tqdm(mix_list):
        clipping = detect_clipping(wav_path)
        mix_clip_dict.setdefault(clipping, []).append(wav_path)

    print("Проверяем источники")
    for wav_path in tqdm(sources_list):
        clipping = detect_clipping(wav_path)
        source_clip_dict.setdefault(clipping, []).append(wav_path)


    print("\n\n\n==================Результаты==================")
    hard_len = len(source_clip_dict["Hard"])
    none_len = len(source_clip_dict["None"])
    if hard_len != 0:
        s_clip_perc = hard_len / (hard_len + none_len) * 100
        print(f"Присутствует {s_clip_perc:.2f}% файлов с клиппингом в источниках")
    else:
        print("Клиппинг в источниках отсутствует")

    hard_len = len(mix_clip_dict["Hard"])
    none_len = len(mix_clip_dict["None"])
    if hard_len != 0:
        mix_clip_perc = hard_len / (hard_len + none_len) * 100
        print(f"Присутствует {mix_clip_perc:.2f}% файлов с клиппингом в смесях")
    else:
        print("Клиппинг в смесях отсутствует")


# пример использования
if __name__ == "__main__":
    args = parser.parse_args()
    main(args)
