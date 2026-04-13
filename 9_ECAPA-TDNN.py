import math
import os
from pathlib import Path

import numpy as np
import librosa
import torch
from matplotlib import pyplot as plt
from scipy.stats import gaussian_kde

from speechbrain.inference import EncoderClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap
from tqdm import tqdm

ecapa_tdnn_savedir = Path.home()/ "Documents" / "sb_models" / "spkrec-ecapa-voxceleb"
# загрузка предобученной модели (скачет в savedir один раз)
clf = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir=ecapa_tdnn_savedir
)
model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    trust_repo=True
)
(get_speech_timestamps, _, read_audio, _, _) = utils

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

def load_speech_only(filename, sr=None):
    wav, sr = librosa.load(filename, sr=sr, mono=True)
    wav = torch.from_numpy(wav)
    timestamps, _ = vad_timestamps_and_mask(wav, sr, model)
    n_samples = len(wav)
    #wav_np = wav.numpy()
    res = torch.empty(0)#numpy.array(0)
    #for t in timestamps:
    for seg in timestamps:
        s = seg['start']     #max(0, min(n_samples, int(s)))
        e = seg['end']
        res = torch.cat((res, wav[s:e]), dim=0)  #np.concatenate((res,wav_np[s:e]))

    res = res.unsqueeze(0)
    return res, sr

def audio_to_mfcc_librosa(y, sr, n_mfcc=12, win_ms=25, overlap_ms=10):
    """
    Возвращает mfcc (numpy.array) формы (n_mfcc, n_frames).
    win_ms = 25 (ms), overlap_ms = 10 (ms) --> hop_ms = win_ms - overlap_ms = 15 ms.
    sr: если None, librosa.load загрузит оригинальную частоту.
    """
    # загрузка (конвертируем в моно)

    # параметры в сэмплах
    frame_length = int(round(sr * win_ms / 1000.0))   # длина окна в сэмплах (25 ms)
    hop_length  = int(round(sr * (win_ms - overlap_ms) / 1000.0))  # шаг = 15 ms

    # n_fft можно взять >= frame_length; librosa автоматически дополнит нулями
    n_fft = max(512, 1 << (frame_length - 1).bit_length())  # округление вверх к степени 2, min 512

    # получение MFCC (по умолчанию librosa использует mel filterbank, лог-мел, DCT -> mfcc)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=frame_length,
        window='hann',
        center=True
    )

    # --- 4. Дельты ---
    mfcc_delta = librosa.feature.delta(mfcc, order=1)  # Δ
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)  # ΔΔ

    # --- 5. Объединяем (опционально) ---
    # Результат: (n_mfcc*3, n_frames)
    mfcc_all = np.vstack([mfcc, mfcc_delta, mfcc_delta2])

    # mfcc.shape = (n_mfcc, n_frames)
    return mfcc_all, sr, frame_length, hop_length

def agg_stats(X):
    # X: shape (T, F)
    # T, F = X.shape
    res_dict = {
        'mean': np.mean(X, axis=1),
        'median': np.median(X, axis=1),
        'q25': np.percentile(X, 25, axis=1),
        'q75': np.percentile(X, 75, axis=1),
        #'min': np.min(X, axis=1),
        #'max': np.max(X, axis=1),
        'std': X.std(axis=1, ddof=0)}

    res = []
    for el in res_dict.values():
        res = np.concatenate([res, el])
    res = res.reshape(1, -1)

    return res

def pca_process(data, components=50):
    # X: numpy array shape (N, 180)
    pca = PCA(n_components=components)


    data_reduced = pca.fit_transform(data)  # shape (N, k) — проекции на k компонент
    comp = pca.components_  # shape (k, 180) — базисные векторы
    explained = pca.explained_variance_ratio_  # доля дисперсии для каждой компоненты

    # восстановление в исходное пространство (приближённо)
    #X_approx = pca.inverse_transform(data_reduced)  # shape (N, 180)

    return data_reduced

def umap_process(data):
    # 2. настройка UMAP
    embedder = umap.UMAP(
        n_components=2,  # целевая размерность (2D)
        n_neighbors=150,
        min_dist=0.15,  # минимальная дистанция между точками в эмбеддинге
        metric='cosine',  # расстояние; для векторов признаков часто cosine или euclidean
        random_state=1234,
        verbose = True
    )

    # 3. получение эмбеддинга
    Z = embedder.fit_transform(data)  # Z.shape == (100, 2)
    return Z

def l2_via_grid(samples_p, grid_size=1000, bw_method='scott'):
    # samples_p: np.array (n,2) for UMAP; q is uniform on bbox
    Z = np.asarray(samples_p)
    x, y = Z[:, 0], Z[:, 1]
    margin = 0.1
    xmin, xmax = x.min() - margin * (x.max() - x.min()), x.max() + margin * (x.max() - x.min())
    ymin, ymax = y.min() - margin * (y.max() - y.min()), y.max() + margin * (y.max() - y.min())
    # build grid (cell centers)
    xs = np.linspace(xmin, xmax, grid_size, endpoint=False) + (xmax-xmin)/(2*grid_size)
    ys = np.linspace(ymin, ymax, grid_size, endpoint=False) + (ymax-ymin)/(2*grid_size)
    X, Y = np.meshgrid(xs, ys)
    positions = np.vstack([X.ravel(), Y.ravel()])

    # KDE for p
    kde = gaussian_kde(samples_p.T)
    p_vals = kde(positions).reshape(grid_size, grid_size)
    # Normalize KDE to integrate to 1 on bbox (numeric)
    area = (xmax-xmin)*(ymax-ymin)
    cell_area = area / (grid_size*grid_size)
    # current integral approx
    current_mass = np.sum(p_vals) * cell_area
    p_vals = p_vals / current_mass  # ensure integrates to 1 on bbox

    # uniform q on bbox
    q_val = 1.0 / area
    q_vals = np.full_like(p_vals, q_val)

    diff2 = (p_vals - q_vals)**2
    integral_approx = np.sum(diff2) * cell_area
    L2 = math.sqrt(integral_approx)
    return L2


def plot_umap_kde(
    Z,
    title,
    gridsize=300,
    bandwidth=None,
    cmap="viridis",
    figsize=(7,6),
    scatter=False,
    scatter_s=5,
    scatter_alpha=0.25,
    log_scale=False,
    savepath=None
):
    """
    Построить 2D KDE-плотность для UMAP-эмбеддинга Z (n,2).
    Возвращает (fig, ax).
    Параметры:
      Z : array-like, shape (n,2)
      gridsize : int, разрешение сетки для оценки плотности
      bandwidth : None или str/float для gaussian_kde.bw_method
      cmap : matplotlib colormap
      figsize : tuple
      scatter : bool, отрисовывать точки поверх плотности
      scatter_s, scatter_alpha : параметры точек
      log_scale : если True, отображается log1p(плотность)
      savepath : путь для сохранения изображения (если нужно)
    """
    Z = np.asarray(Z)
    if Z.ndim != 2 or Z.shape[1] != 2:
        raise ValueError("Z must be shape (n,2)")
    x, y = Z[:,0], Z[:,1]

    kde = gaussian_kde(np.vstack([x, y]), bw_method=bandwidth)
    print(f"L2-метрика равна {l2_via_grid(Z)}")


    xi = np.linspace(x.min(), x.max(), gridsize)
    yi = np.linspace(y.min(), y.max(), gridsize)
    xi_mesh, yi_mesh = np.meshgrid(xi, yi)
    coords = np.vstack([xi_mesh.ravel(), yi_mesh.ravel()])
    zi = kde(coords).reshape(xi_mesh.shape)


    if log_scale:
        zi = np.log1p(zi)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        zi,
        origin='lower',
        extent=[x.min(), x.max(), y.min(), y.max()],
        aspect="auto",
        interpolation="bilinear",
        cmap=cmap
    )
    cbar = fig.colorbar(im, ax=ax)
    #cbar.set_label("log(плотность)" if log_scale else "плотность")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_title(title)

    if scatter:
        ax.scatter(x, y, s=scatter_s, alpha=scatter_alpha, linewidths=0, rasterized=True)

    plt.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=500, bbox_inches="tight")
    return fig, ax

def show_plt(data, title, savepath=None):
    plt.figure(figsize=(6, 5))
    plt.scatter(data[:, 0], data[:, 1], s=1)
    plt.xlabel('UMAP1')
    plt.ylabel('UMAP2')
    plt.title(title)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=500, bbox_inches="tight")
    plt.show()

def ecapa_process(data):
    emb = clf.encode_batch(data)  # tensor [batch, emb_dim]
    emb = emb.squeeze(1).detach().cpu().numpy()  # numpy вектор
    return emb


def pad_batch(tensor_list):
    max_len = max(t.shape[1] for t in tensor_list)
    padded = []
    for t in tensor_list:
        if t.shape[1] < max_len:
            t = torch.nn.functional.pad(t, (0, max_len - t.shape[1]))
        padded.append(t)  # добавляем batch-dim
    return torch.cat(padded, dim=0)

def get_speech_list1(root):
    speech_list = []
    for dirpath, dirnames, filenames in os.walk(root):
        if 'spk1_reverb.wav' in filenames and 'spk2_reverb.wav' in filenames:
            speech_list.append(Path(dirpath) / 'spk1_reverb.wav')
            speech_list.append(Path(dirpath) / 'spk2_reverb.wav')
    return speech_list

def get_speech_list2(root, dataset):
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

    speech_list = []

    for subset in subsets:
        for split in splits:
            for el in Path(os.path.join(root, subset, split)).rglob("*.wav"):
                speech_list.append(el)
    return speech_list

def process_data(root_path, dataset, rewrite=False):
    dataset_dict = {1: ["echoset"], 2: ["librimix", "lombardgrid", "lrs2mix", "dns2mix"]}

    speech_list = []
    emb_list = np.empty((0, 192))
    batch_size = 1

    print("Выполняется обработка...")
    if dataset.lower() in dataset_dict[1]:
        speech_list = get_speech_list1(root_path)
    elif dataset.lower() in dataset_dict[2]:
        speech_list = get_speech_list2(root_path, dataset)

    for i in tqdm(range(0, len(speech_list), batch_size)):
        try:
            batch_files = speech_list[i:i + batch_size]
            wavs = [load_speech_only(f)[0] for f in batch_files]
            pad_wavs = pad_batch(wavs)
            if len(pad_wavs[0]) == 0:
                continue
            emb = ecapa_process(pad_wavs)
            emb_list = np.concatenate((emb_list, emb), axis=0)
        except Exception as e:
            print(e)

    np.save("9_TDNN_res.npy", emb_list)
    tdnn = np.load("9_TDNN_res.npy")

    data = pca_process(tdnn)
    fin_result = umap_process(data)

    np.save("9_UMAP_res.npy", fin_result)
    data = np.load("9_UMAP_res.npy")

    show_plt(data, f"Распределение данных в {dataset} (ECAPA-TDNN)", savepath=f"9_Plot_{dataset}.png")
    plot_umap_kde(data, f"Плотность распределения {dataset} (ECAPA-TDNN)", savepath=f"9_KDE_{dataset}.png")



#=========MAIN==============
def main():
    root = Path("./Libri2Mix")
    process_data(root, "LibriMix")


if __name__ == "__main__":
    main()

