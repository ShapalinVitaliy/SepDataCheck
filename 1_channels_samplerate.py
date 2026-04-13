import argparse
import os
import random
import wave
from collections import Counter
from importlib.metadata import files
from pathlib import Path

import soundfile as sf
from tqdm import tqdm


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default="./Libri2Mix",
                    help='Путь к датасету')
parser.add_argument('--verbose', type=bool, default=True,
                    help='Информация о процессе чтения')

def count_files(path):
    total = 0
    with os.scandir(path) as it:
        for entry in it:
            if entry.is_file():
                total += 1
            elif entry.is_dir():
                total += count_files(entry.path)
    return total


def get_channels_sr_sw(path):
    try:
        with wave.open(path, 'rb') as wf:
            channels = wf.getnchannels()
            sr = wf.getframerate()
            sampwidth = wf.getsampwidth()

            return channels, sr, sampwidth

    except Exception as e:
        return f"ERROR: {e}"

def print_res(chan_count, sr_count, files_chan_dir, files_sr_dir):
    print("\n\n\n==================Результаты==================")

    if len(chan_count) == 1:
        only_chan = next(iter(chan_count))
        print(f"Все файлы имеют одинаковое количество каналов: {only_chan}")
    else:
        print("Встречается разное количество каналов")
        chan_max = max(chan_count.values())
        for key, count in chan_count.items():
            print(f"В {chan_count[key]} файлах кол-во каналов равно {key}")
            if chan_max != chan_count[key]:
                for file in files_chan_dir[key]:
                    print(file)
            print("---")
        print("-------")


    if len(sr_count) == 1:
        only_sr = next(iter(sr_count))
        print(f"Все файлы имеют одинаковую частоту дискретизации: {only_sr}")
    else:
        print("Встречается разная частота дискретизации")
        sr_max = max(sr_count.values())
        for key, count in sr_count.items():
            print(f"В {sr_count[key]} файлах частота равна {key} Гц")
            if sr_max != sr_count[key]:
                for file in files_sr_dir[key]:
                    print(file)
            print("---")

#Echoset
def get_files_list1(root):
    files_list = []
    for wav_path in root.rglob("*.wav"):
        files_list.append(wav_path)
    return files_list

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

    root = str(os.path.join(root, path))

    files_list = []

    for subset in subsets:
        for split in splits:
            for el in Path(os.path.join(root, subset, split)).rglob("*.wav"):
                files_list.append(el)
    return files_list



#For EchoSet
def process_data(root, dataset):
    dataset_dict = {1: ["echoset"], 2:["librimix", "lombardgrid", "lrs2mix", "dns2mix"]}

    filenames_chan_dir = {}
    filenames_sr_dir = {}

    files_list = []

    chan_count = Counter()
    sr_count = Counter()

    print("Идет чтение данных...")
    if dataset.lower() in dataset_dict[1]:
        files_list = get_files_list1(root)
    elif dataset.lower() in dataset_dict[2]:
        files_list = get_files_list2(root, dataset)
    print("Обработка")

    for wav_path in tqdm(files_list):
        keys = get_channels_sr_sw(str(wav_path))

        filenames_chan_dir.setdefault(keys[0], []).append(str(wav_path))
        filenames_sr_dir.setdefault(keys[1], []).append(str(wav_path))
        chan_count[keys[0]] += 1
        sr_count[keys[1]] += 1

    return chan_count, sr_count, filenames_chan_dir, filenames_sr_dir


def main(args):
    root = Path(args.root_path)

    chan_count, sr_count, files_chan, files_sr = process_data(root, "LibriMix")
    print_res(chan_count, sr_count, files_chan, files_sr)


if __name__ == "__main__":
    args = parser.parse_args()
    main(args)
