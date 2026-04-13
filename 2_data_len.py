import argparse
import os
from pathlib import Path

import soundfile as sf
from torch import split
from tqdm import tqdm




parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default="./Libri2Mix",
                    help='Путь к датасету')


def get_frames(path):
    info = sf.info(path)
    return info.frames

def check_dirs(dirs):
    mismatches = []

    for filelist in tqdm(dirs, total=len(dirs)):
        #filenames = set(os.listdir(dirpath))
        # если некоторые файлы отсутствуют — считаем несовпадающей
        if len(filelist) != 3:
            mismatches.append(filelist)
            continue

        # все файлы на месте — получаем количество сэмплов (frames)
        try:
            frames = [get_frames(file) for file in filelist]
        except Exception:
            mismatches.append(filelist)
            continue

        if not (frames[0] == frames[1] == frames[2]):
            mismatches.append(filelist)

    return mismatches



#For EchoSet
def get_files_list1(root):
    TARGETS = ["mix.wav", "spk1_reverb.wav", "spk2_reverb.wav"]
    files = []

    for dirpath, dirnames, filenames in os.walk(root):
        if any(t in filenames for t in TARGETS):
            source_mix_list = []
            for file in filenames:
                source_mix_list.append(os.path.join(dirpath, file))
            files.append(source_mix_list)

    return files

def collect_triples(root, subsets, splits):
    triples = []
    missing = []

    for subset in subsets:
        s1_dir = root / subset / splits[0]
        s2_dir = root / subset / splits[1]
        mix_dir = root / subset / splits[2]

        if not (s1_dir.exists() and s2_dir.exists() and mix_dir.exists()):
            # пропустить split если структура не соответствует
            continue

        # карты: ключ -> Path
        s1_map = {p.stem: p for p in s1_dir.glob("*.wav")}
        s2_map = {p.stem: p for p in s2_dir.glob("*.wav")}
        mix_map = {p.stem: p for p in mix_dir.glob("*.wav")}

        all_keys = set(s1_map) | set(s2_map) | set(mix_map)
        for key in sorted(all_keys):
            p1 = s1_map.get(key)
            p2 = s2_map.get(key)
            pm = mix_map.get(key)
            if p1 and p2 and pm:
                triples.append([str(p1), str(p2), str(pm)])
            else:
                missing.append((subset, key))
                paths = [str(p) for p in (p1, p2, pm) if p is not None]
                if paths:
                    triples.append(paths)

    return triples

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

    files = []

    #dirpath = Path(os.path.join(root, path))
    files = collect_triples(root, subsets, splits)
    return files

def get_bad_files(root, dataset):
    dataset_dict = {1: "echoset", 2:["librimix", "lombardgrid", "lrs2mix", "dns2mix"]}
    files_list = []

    print("Идет чтение данных...")
    if dataset.lower() in dataset_dict[1]:
        files_list = get_files_list1(root)
    elif dataset.lower() in dataset_dict[2]:
        files_list = get_files_list2(root, dataset)
    print("Обработка...")

    bad = check_dirs(files_list)

    return bad

def print_bad_files(bad_list):
    if not bad_list:
        print("Ошибок не обнаружено")
    else:
        print(f"Найдено несовпадающих смесей: {len(bad_list)}")
        logpath = os.path.join("2_log.txt")
        with open(logpath, "w", encoding="utf-8") as f:
            f.write(f"Найдено {len(bad_list)} ошибок в:\n\n")
            for filelist in bad_list:
                for file in filelist:
                    f.write(file + "\n")
                f.write("\n")
        print(f"Пути записаны в {logpath}")


def main(args):
    root = Path(args.root_path)
    dataset = "LibriMix"

    bad = get_bad_files(root, dataset)

    print_bad_files(bad)





if __name__ == "__main__":
    args = parser.parse_args()
    main(args)