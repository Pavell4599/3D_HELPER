"""
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia -y
"""


# =============================================================================
#  MVCNN — 3D-классификация на ModelNet10 (локальный запуск, PyTorch + CUDA)
# =============================================================================
#  Статья: Su, Maji, Kalogerakis, Learned-Miller.
#          "Multi-view Convolutional Neural Networks for 3D Shape Recognition",
#          ICCV 2015, arXiv:1505.00880.
#
#  ГЛАВНАЯ ИДЕЯ (и отличие от PointNet / PointNet++):
#    PointNet работает с 3D-объектом как с облаком точек. MVCNN вообще не подаёт
#    в сеть 3D-данные. Вместо этого объект «фотографируется» виртуальными камерами
#    с 12 сторон, и получившиеся 12 обычных картинок обрабатывает ОБЫЧНАЯ 2D-свёрточная
#    сеть, предобученная на ImageNet. Признаки 12 видов склеиваются в один
#    дескриптор объекта слоем view-pooling (поэлементный максимум по видам).
#
#  Пайплайн целиком (блоки идут в том же порядке, что и в программах PointNet):
#    A) Читаем CSV-метаданные, чистим мусор, чиним путь класса night_stand.
#    B) Парсер .off + РЕНДЕРЕР: меш -> 12 изображений 224x224 (вместо сэмплирования точек).
#    C) Один раз рендерим все объекты и сохраняем картинки в .npy-кэш на диск.
#    D) Dataset: отдаёт пачку из 12 видов одного объекта + метку.
#    E) Модель MVCNN: CNN1 (общая для всех видов) -> view-pooling -> CNN2 (классификатор).
#    F) Циклы обучения и оценки.
#    G) Обучение в ДВА этапа: 1) каждая картинка отдельно, 2) все 12 видов вместе.
#    H) Графики обучения.
#    I) Итоговая оценка на test: отчёт по классам и confusion matrix.
#    J) Визуализация: исходный меш + 12 видов, которые видела сеть, + предсказание.
# =============================================================================

# --- 0. ФИКС OpenMP ДО любых импортов torch/numpy -----------------------------
# В Anaconda на Windows одновременно подгружаются две копии OpenMP-рантайма
# (libiomp5md.dll от MKL и libomp.dll от PyTorch). Без этой строки импорт torch
# падает с "OMP: Error #15". Ставим переменную окружения самым первым делом.
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# Меньше фрагментации видеопамяти при динамическом выделении тензоров.
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import math
import numpy as np
import pandas as pd
import time
import random
import warnings
warnings.filterwarnings('ignore')
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision                                   # <<< НОВОЕ: отсюда берём предобученную 2D-сеть
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split  # <<< НОВОЕ: отделяем validation от train

# --- 1. CUDA / cuDNN ускорения ------------------------------------------------
# Те же флаги, что и в PointNet. Для MVCNN они даже важнее: здесь работают
# настоящие 2D-свёртки по картинкам 224x224, и cuDNN/TF32 дают заметный выигрыш.
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

USE_AMP = True       # mixed precision (bfloat16): почти вдвое меньше видеопамяти на свёртках
USE_COMPILE = False  # torch.compile: на Windows капризен, оставляем выключенным

# Выбор устройства: GPU если доступен, иначе CPU (код сам переключится).
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Устройство: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)} | "
          f"cuDNN benchmark={torch.backends.cudnn.benchmark}, "
          f"TF32={torch.backends.cuda.matmul.allow_tf32}, bf16(AMP)={USE_AMP}")

# --- 2. Пути и гиперпараметры -------------------------------------------------
DATA_ROOT = r"C:\Users\Матвей\Documents\GitHub\projects\3D classification\ModelNet10"                #корень с папками классов
CSV_PATH  = r"C:\Users\Матвей\Documents\GitHub\projects\3D classification\metadata_modelnet10.csv"

# ---- Параметры рендеринга (как в статье, 1-я схема камер) ----
NUM_VIEWS     = 12     # число видов на объект: камеры стоят по кругу через 360/12 = 30 градусов
ELEVATION_DEG = 30.0   # камеры приподняты на 30 градусов над «полом» и смотрят в центр объекта
UP_AXIS       = 'z'    # вертикальная ось мешей ('x', 'y' или 'z') — см. пояснение ниже
# !!! ОРИЕНТАЦИЮ ДАННЫХ НУЖНО ПРОВЕРЯТЬ ДЛЯ КАЖДОГО ДАТАСЕТА !!!
# Единого стандарта «где верх» у 3D-моделей нет, у каждого набора данных своё соглашение:
#   * ModelNet10, исходные .off (наш случай) — вертикаль Z. Проверено на файлах датасета:
#     стулья вытянуты вдоль Z, столы и кровати вдоль Z самые плоские. Кроме того, объекты
#     внутри класса выровнены и по повороту вокруг вертикали («лицом» в одну сторону).
#   * ModelNet40, исходные .off — вертикаль, как правило, тоже Z, но по повороту вокруг неё
#     объекты выровнены не во всех классах.
#   * ModelNet40 в виде готовых облаков точек (.h5 от авторов PointNet) — вертикаль Y.
#   * ShapeNet — вертикаль Y.
#   * Сканы и модели «из интернета» — ориентация вообще произвольная.
# Почему это важно именно здесь: камеры расставляются по кругу ВОКРУГ вертикальной оси
# и приподняты НАД полом. Если ось указана неверно, камеры будут кружить вокруг лежащего
# на боку объекта и снимать его снизу/сверху: программа не упадёт и даже чему-то научится,
# но точность окажется ниже, и по цифрам причину не понять.
# (То же касается аугментации поворотом в PointNet: вращать облако нужно вокруг вертикали.)
# КАК ПРОВЕРИТЬ: перед обучением программа сохраняет файл mvcnn_views_preview.png — по одному
# объекту каждого класса со всех 12 камер (конец блока D). На нём стулья должны стоять
# на ножках, а камера — смотреть на них немного сверху. Если объекты лежат на боку или
# перевёрнуты, поменяйте UP_AXIS; кэш после этого перестроится автоматически.
IMG_SIZE     = 224    # размер картинки: стандартный вход сетей, предобученных на ImageNet
SUPERSAMPLE   = 2      # рендерим в 2x разрешении и уменьшаем -> сглаженные края (anti-aliasing)
CAM_DIST      = 2.5    # расстояние от камеры до центра объекта (объект вписан в сферу радиуса 1)

# ---- Параметры модели и обучения ----
BACKBONE      = 'vgg11'   # 'vgg11' или 'alexnet'. В статье VGG-M (5 conv + 3 fc); в torchvision её нет.
                          # vgg11 — ближайший аналог из семейства VGG; alexnet — тоже 5 conv + 3 fc,
                          # он в ~10 раз легче и быстрее, но чуть менее точен.
PRETRAINED    = True      # брать веса ImageNet (ключевая часть метода; без них точность заметно ниже)
BATCH_SIZE    = 8         # ОБЪЕКТОВ за шаг. Картинок за шаг = 8 * 12 = 96. Мало VRAM -> ставьте 4.
STAGE1_EPOCHS = 5         # этап 1: дообучаем сеть на отдельных картинках (каждый вид = свой пример)
STAGE2_EPOCHS = 15        # этап 2: обучаем MVCNN целиком (12 видов -> view-pooling -> класс)
LEARNING_RATE = 5e-5      # МАЛЕНЬКИЙ lr: мы дообучаем уже обученную сеть, большим шагом её можно «сломать»
WEIGHT_DECAY  = 1e-4
VAL_FRACTION  = 0.1       # доля train, откладываемая под validation (по ней выбираем лучшую эпоху).
                          # 0 -> лучшая эпоха выбирается прямо по test, как в программах PointNet
                          # (так делать не совсем честно, но тогда три программы сравниваются одинаково).
SEED          = 42        # фиксируем случайность: разбиение train/val и обучение воспроизводимы
PRINT_EVERY   = 1
NUM_WORKERS   = 0         # 0 безопасно для Spyder/Windows; из терминала можно 4

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# Контекст смешанной точности (None на CPU, чтобы не падало).
autocast = (torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
            if (USE_AMP and device.type == 'cuda') else None)


# =============================================================================
#  БЛОК A. ЧТЕНИЕ И ОЧИСТКА МЕТАДАННЫХ
# =============================================================================
# CSV имеет 4 колонки: object_id, class, split, object_path.
# В нём есть две проблемы, которые надо починить до обучения:
#   (а) мусорные строки от macOS вида: ,.DS,toilet,.DS/toilet/.off
#   (б) для класса night_stand имя класса в CSV обрезано до "night", и путь записан как
#       "night/train/night_stand_0001.off", а папка на диске называется "night_stand".
df = pd.read_csv(CSV_PATH)

# (а) Убираем строки, где в пути или имени класса фигурирует служебный ".DS",
#     а также строки с пустым путём. regex=False — ищем буквально ".DS"
#     (иначе точка означала бы «любой символ»).
df = df.dropna(subset=['object_path'])
df = df[~df['object_path'].astype(str).str.contains('.DS', regex=False)]
df = df[~df['class'].astype(str).str.contains('.DS', regex=False)]

# Приводим слэши к разделителю ОС (на Windows '/' тоже работает, но так чище).
df['object_path'] = df['object_path'].str.replace('/', os.sep, regex=False)

def _exists(p):
    return os.path.isfile(os.path.join(DATA_ROOT, p))

# (б) Чиним путь. Настоящее имя папки класса восстанавливаем из ИМЕНИ ФАЙЛА:
#     "night_stand_0001.off" -> отрезаем номер -> "night_stand". Подставляем его вместо
#     неверной папки и, если такой файл действительно есть, исправляем и путь, и имя класса.
def _fix_row(row):
    p = row['object_path']
    if _exists(p):
        return row                                    # путь и так верный — ничего не трогаем
    parts = p.split(os.sep)                           # [..., папка_класса, split, файл]
    if len(parts) >= 3:
        folder = os.path.splitext(parts[-1])[0].rsplit('_', 1)[0]   # night_stand_0001 -> night_stand
        alt = os.sep.join(parts[:-3] + [folder] + parts[-2:])
        if _exists(alt):
            row['object_path'] = alt
            row['class'] = folder                     # "night" -> "night_stand"
    return row

df = df.apply(_fix_row, axis=1)

# Фильтруем файлы, которых физически нет на диске. ВАЖНО: делаем это ПОСЛЕ починки пути,
# иначе мы бы выкинули ВЕСЬ класс night_stand и модель училась бы на 9 классах вместо 10.
mask = df['object_path'].apply(_exists)
n_missing = int((~mask).sum())
print(f"Отсутствует файлов на диске: {n_missing}")
df = df[mask].reset_index(drop=True)

# Маппинг "имя класса -> целочисленный индекс 0..9" и обратный словарь.
# sorted() гарантирует одинаковый порядок индексов при каждом запуске.
classes = sorted(df['class'].unique())
class_to_idx = {c: i for i, c in enumerate(classes)}
idx_to_class = {i: c for c, i in class_to_idx.items()}
NUM_CLASSES = len(classes)

# Разделение на train/test берём прямо из колонки split датасета.
df_train = df[df['split'] == 'train'].reset_index(drop=True)
df_test  = df[df['split'] == 'test'].reset_index(drop=True)

print(f"Классы ({NUM_CLASSES}): {classes}")
print(f"Объектов всего: {len(df)}  |  train: {len(df_train)}  |  test: {len(df_test)}")
if NUM_CLASSES != 10:
    print("  ВНИМАНИЕ: ожидалось 10 классов ModelNet10 — проверьте пути и CSV!")


# =============================================================================
#  БЛОК B. ПАРСЕР .off И РЕНДЕРЕР «МЕШ -> 12 КАРТИНОК»   <<< ГЛАВНОЕ ОТЛИЧИЕ ОТ PointNet
# =============================================================================
# В PointNet этот блок превращал меш в облако точек. Здесь он превращает меш в набор
# изображений. Рендерер написан на чистом PyTorch (никаких OpenGL / pytorch3d ставить
# не нужно) и работает на том же device, что и обучение.
def read_off(file_path):
    """Читает .off и возвращает (verts[N,3], faces[F,3]).

    Формат .off:
        строка 1: "OFF"
        далее   : n_verts n_faces 0
        далее   : n_verts строк координат  x y z
        далее   : n_faces строк граней     n v1 v2 v3 ...
    В ModelNet40 у части файлов заголовок СКЛЕЕН с числами без пробела: "OFF490 518 0".
    В ModelNet10 таких файлов нет (проверены заголовки всех 4899 файлов), но на случай
    перехода на ModelNet40 числа берём как header[3:] — всё, что идёт после букв "OFF".
    Любые полигоны с n>3 вершин триангулируются «веером», чтобы faces всегда был [F,3]."""
    with open(file_path, 'r') as f:
        lines = f.readlines()

    header = lines[0].strip()
    if header == 'OFF':                       # заголовок и числа на разных строках
        counts = lines[1].split()
        start = 2
    elif header.startswith('OFF'):            # "OFF490 518 0" или "OFF 490 518 0" в одну строку
        counts = header[3:].split()
        start = 1
    else:
        raise ValueError(f"Не .off файл: {file_path}")
    n_verts, n_faces = int(counts[0]), int(counts[1])

    # Вершины: берём ровно n_verts строк координат.
    verts = np.array([list(map(float, lines[i].split()[:3]))
                      for i in range(start, start + n_verts)], dtype=np.float32)

    # Грани + триангуляция веером: полигон (v0,v1,...,vk) -> (v0,v1,v2),(v0,v2,v3),...
    faces = []
    for i in range(start + n_verts, start + n_verts + n_faces):
        toks = lines[i].split()
        idxs = list(map(int, toks[1:1 + int(toks[0])]))   # ровно n индексов (после них могут идти цвета)
        for k in range(1, len(idxs) - 1):
            faces.append((idxs[0], idxs[k], idxs[k + 1]))
    faces = np.array(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0:
        raise ValueError("в файле нет граней")
    return verts, faces


def normalize_mesh(verts, faces):
    """Центрирует меш и вписывает его в единичную сферу (аналог Normalize из PointNet).

    Центр — это центроид ПОВЕРХНОСТИ: среднее центров треугольников с весами-площадями
    (так определён центроид в статье; камеры смотрят именно в него). Простое среднее
    вершин не годится: у CAD-моделей вершины распределены очень неравномерно."""
    tri = verts[faces].astype(np.float64)                     # [F, 3, 3]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not np.isfinite(tri).all() or areas.sum() <= 0:
        raise ValueError("вырожденный меш (нулевая площадь или NaN)")
    centroid = (tri.mean(axis=1) * areas[:, None]).sum(axis=0) / areas.sum()
    verts = verts.astype(np.float64) - centroid
    # Масштаб считаем только по вершинам, которые реально входят в грани
    # («висящие» вершины без граней не должны влиять на размер объекта).
    scale = np.linalg.norm(verts[np.unique(faces)], axis=1).max()
    return (verts / scale).astype(np.float32)


def make_cameras(num_views, elevation_deg, up_axis, cam_dist):
    """Расставляет виртуальные камеры по кругу вокруг объекта (1-я схема из статьи).

    Все камеры находятся на одной высоте (угол elevation над горизонтом), стоят через
    равные углы по азимуту и смотрят в начало координат (= центроид объекта).
    Возвращает:
        cam_pos [V, 3]    — положения камер в мировых координатах;
        cam_rot [V, 3, 3] — строки матрицы = оси камеры (right, up, forward) в мировых координатах.
                            Умножение точки на эту матрицу переводит её в систему координат камеры."""
    # Тройка (a, b, up) — правая система координат: a и b лежат в плоскости «пола».
    axes = {'x': ([0, 1, 0], [0, 0, 1], [1, 0, 0]),
            'y': ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
            'z': ([1, 0, 0], [0, 1, 0], [0, 0, 1])}
    a, b, up = (np.array(v, dtype=np.float64) for v in axes[up_axis])
    el = math.radians(elevation_deg)
    pos, rot = [], []
    for k in range(num_views):
        az = 2.0 * math.pi * k / num_views                    # азимут k-й камеры
        p = cam_dist * (math.cos(el) * (math.cos(az) * a + math.sin(az) * b) + math.sin(el) * up)
        forward = -p / np.linalg.norm(p)                      # камера смотрит в центр
        right = np.cross(forward, up); right /= np.linalg.norm(right)
        cam_up = np.cross(right, forward)                     # «верх» кадра
        pos.append(p); rot.append(np.stack([right, cam_up, forward]))
    return (torch.tensor(np.array(pos), dtype=torch.float32, device=device),
            torch.tensor(np.array(rot), dtype=torch.float32, device=device))


# Камеры одинаковы для всех объектов — создаём их один раз.
CAM_POS, CAM_ROT = make_cameras(NUM_VIEWS, ELEVATION_DEG, UP_AXIS, CAM_DIST)

# Фокусное расстояние перспективной проекции. Подобрано так, чтобы единичная сфера,
# в которую вписан объект, занимала 95% кадра: объект всегда целиком в кадре и крупно.
FOCAL = math.sqrt(CAM_DIST ** 2 - 1.0) * 0.95

# Коэффициенты модели освещения Фонга: фоновый свет + диффузный + зеркальный блик.
# В статье отмечено, что конкретные коэффициенты освещения на результат почти не влияют.
K_AMBIENT, K_DIFFUSE, K_SPECULAR, SHININESS = 0.25, 0.60, 0.15, 16.0
RASTER_CHUNK = 2_000_000   # сколько пар «треугольник-пиксель» обрабатывать за раз (ограничивает память)


def rasterize(tri_xy, tri_invz, tri_shade, size):
    """Растеризация с Z-буфером: закрашивает треугольники, оставляя в каждом пикселе БЛИЖАЙШИЙ.

    tri_xy   [T, 3, 2] — экранные координаты (в пикселях) трёх вершин каждого треугольника;
    tri_invz [T, 3]    — 1/глубина вершин (чем больше, тем ближе к камере);
    tri_shade[T]       — яркость треугольника (0..1), одна на всю грань (flat shading);
    return   [size, size] — картинка: белый фон (1.0) + серый объект.

    Как это сделано БЕЗ цикла по треугольникам:
      1) для каждого треугольника берём его ограничивающий прямоугольник в пикселях;
      2) «разворачиваем» все прямоугольники в один длинный список пар (треугольник, пиксель);
      3) для каждой пары барицентрическими координатами проверяем, лежит ли центр пикселя
         внутри треугольника, и интерполируем глубину;
      4) Z-буфер: scatter по номеру пикселя с операцией max по 1/z оставляет ближайшую грань."""
    dev = tri_xy.device
    zbuf = torch.zeros(size * size, device=dev)        # 1/z ближайшей грани; 0 = пусто (бесконечно далеко)
    img = torch.ones(size * size, device=dev)          # белый фон

    xs, ys = tri_xy[..., 0], tri_xy[..., 1]            # [T, 3]
    # Ограничивающий прямоугольник в целых пикселях (центр пикселя (i, j) имеет координаты (i, j)).
    x0 = xs.min(dim=1)[0].ceil().clamp(min=0).long()
    x1 = xs.max(dim=1)[0].floor().clamp(max=size - 1).long()
    y0 = ys.min(dim=1)[0].ceil().clamp(min=0).long()
    y1 = ys.max(dim=1)[0].floor().clamp(max=size - 1).long()
    bw = (x1 - x0 + 1).clamp(min=0)                    # ширина прямоугольника (0, если пикселей нет)
    bh = (y1 - y0 + 1).clamp(min=0)
    cnt = bw * bh                                      # число пикселей-кандидатов у треугольника

    # Удвоенная площадь треугольника на экране со знаком (знак = направление обхода вершин).
    A, B, C = tri_xy[:, 0], tri_xy[:, 1], tri_xy[:, 2]
    area2 = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])

    # Выбрасываем треугольники, не покрывающие ни одного центра пикселя, и вырожденные (видны «с ребра»).
    keep = (cnt > 0) & (area2.abs() > 1e-10)
    tri_xy, tri_invz, tri_shade = tri_xy[keep], tri_invz[keep], tri_shade[keep]
    x0, y0, bw, cnt, area2 = x0[keep], y0[keep], bw[keep], cnt[keep], area2[keep]
    T = tri_xy.shape[0]
    if T == 0:
        return img.view(size, size)

    csum = torch.cumsum(cnt, dim=0)                    # нарастающая сумма — чтобы резать на порции
    start = 0
    while start < T:
        # Берём столько треугольников подряд, чтобы суммарно вышло не больше RASTER_CHUNK пар.
        base = int(csum[start - 1]) if start > 0 else 0
        end = int(torch.searchsorted(csum, torch.tensor(base + RASTER_CHUNK, device=dev), right=True))
        end = min(max(end, start + 1), T)
        c = cnt[start:end]

        # --- шаг 2: список пар (треугольник, пиксель) ---
        tid = torch.repeat_interleave(torch.arange(start, end, device=dev), c)   # номер треугольника для пары
        first = torch.cumsum(c, dim=0) - c                                       # где начинаются пары треугольника
        local = torch.arange(int(c.sum()), device=dev) - torch.repeat_interleave(first, c)  # номер пикселя внутри прямоугольника
        w = bw[tid]
        px = x0[tid] + local % w                       # столбец пикселя
        py = y0[tid] + local // w                      # строка пикселя

        # --- шаг 3: барицентрические координаты центра пикселя P относительно треугольника ABC ---
        P = torch.stack([px, py], dim=1).float()
        a, b, cc = tri_xy[tid, 0] - P, tri_xy[tid, 1] - P, tri_xy[tid, 2] - P
        inv_area = 1.0 / area2[tid]
        wA = (b[:, 0] * cc[:, 1] - b[:, 1] * cc[:, 0]) * inv_area   # вес вершины A
        wB = (cc[:, 0] * a[:, 1] - cc[:, 1] * a[:, 0]) * inv_area   # вес вершины B
        wC = 1.0 - wA - wB                                          # вес вершины C
        # Точка внутри треугольника <=> все три веса неотрицательны. Маленький допуск нужен,
        # чтобы на общем ребре двух треугольников из-за округления не появлялись «дырки».
        inside = (wA >= -1e-4) & (wB >= -1e-4) & (wC >= -1e-4)

        tid, px, py = tid[inside], px[inside], py[inside]
        # 1/z в экранных координатах меняется ЛИНЕЙНО, поэтому при перспективе интерполируем именно его.
        invz = (wA[inside] * tri_invz[tid, 0] + wB[inside] * tri_invz[tid, 1] + wC[inside] * tri_invz[tid, 2])
        pix = py * size + px                           # номер пикселя в «развёрнутой» картинке

        # --- шаг 4: Z-буфер ---
        zbuf.scatter_reduce_(0, pix, invz, reduce='amax', include_self=True)   # ближайшая глубина в каждом пикселе
        win = invz >= zbuf[pix]                        # пары, которые оказались ближайшими
        img[pix[win]] = tri_shade[tid[win]]            # красим пиксель цветом победившей грани
        start = end
    return img.view(size, size)


@torch.no_grad()
def render_views(verts, faces):
    """Рендерит NUM_VIEWS изображений одного меша. Возвращает np.uint8 [V, IMG_SIZE, IMG_SIZE].

    verts — уже нормализованные вершины (центр в 0, единичная сфера), faces — треугольники.
    Для каждой камеры: перенос в систему камеры -> перспективная проекция -> освещение -> растеризация."""
    size = IMG_SIZE * SUPERSAMPLE
    v = torch.from_numpy(verts).to(device)                    # [N, 3]
    f = torch.from_numpy(faces).to(device)                    # [F, 3]
    tri = v[f]                                                # [F, 3, 3] мировые координаты вершин граней
    normal = F.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1), dim=1)  # нормали граней
    center = tri.mean(dim=1)                                  # центры граней [F, 3]

    images = []
    for k in range(NUM_VIEWS):
        pos, rot = CAM_POS[k], CAM_ROT[k]
        right, cam_up, forward = rot[0], rot[1], rot[2]

        # --- геометрия: мир -> камера -> экран ---
        cam = (v - pos) @ rot.T                               # [N, 3]: x вправо, y вверх, z — глубина (>0)
        inv_z = 1.0 / cam[:, 2]
        # Перспективная проекция: делим на глубину (дальние предметы меньше), затем в пиксели.
        # Ось Y переворачиваем: в картинке строки нумеруются сверху вниз.
        sx = (FOCAL * cam[:, 0] * inv_z + 1.0) * 0.5 * size - 0.5
        sy = (1.0 - FOCAL * cam[:, 1] * inv_z) * 0.5 * size - 0.5
        screen = torch.stack([sx, sy], dim=1)                 # [N, 2]

        # --- освещение по модели Фонга (одна яркость на грань) ---
        view_dir = F.normalize(pos - center, dim=1)           # от грани к камере
        # В ModelNet обход вершин непоследователен, и нормаль часто смотрит «внутрь».
        # Поэтому разворачиваем каждую нормаль к камере (двустороннее освещение).
        facing = (normal * view_dir).sum(dim=1, keepdim=True)
        n = torch.where(facing < 0, -normal, normal)
        # Источник света «привязан» к камере: светит из-за левого плеча наблюдателя, немного сверху.
        light = F.normalize(-forward + 0.5 * cam_up - 0.3 * right, dim=0)
        n_dot_l = (n * light).sum(dim=1)
        diffuse = n_dot_l.clamp(min=0)                                        # рассеянный свет
        reflect = 2.0 * n_dot_l[:, None] * n - light                          # отражённый луч
        specular = (reflect * view_dir).sum(dim=1).clamp(min=0) ** SHININESS  # зеркальный блик
        specular = specular * (n_dot_l > 0)
        shade = (K_AMBIENT + K_DIFFUSE * diffuse + K_SPECULAR * specular).clamp(0, 1)   # [F]

        images.append(rasterize(screen[f], inv_z[f], shade, size))

    images = torch.stack(images)                              # [V, size, size], значения 0..1
    if SUPERSAMPLE > 1:                                       # уменьшаем усреднением -> гладкие края
        images = F.avg_pool2d(images[None], SUPERSAMPLE)[0]
    return (images * 255.0).round().to(torch.uint8).cpu().numpy()


# =============================================================================
#  БЛОК C. КЭШ: один раз рендерим все объекты и пишем картинки в .npy
# =============================================================================
# Чтение .off + рендеринг — самое дорогое. Делаем это ОДИН раз и сохраняем массив
# [N, 12, 224, 224] (uint8) на диск. Размер: train ~2.4 ГБ, test ~0.55 ГБ.
# Отличия от кэша в PointNet:
#   * массив большой, поэтому пишем и читаем его через memory-map (не держим целиком в RAM);
#   * рядом кладём файл *_meta.npz со списком путей и параметрами рендера. Если CSV или
#     параметры поменялись, кэш считается устаревшим и строится заново — картинки и метки
#     не могут «разъехаться»;
#   * если меш не прочитался, он НЕ подменяется пустышкой с настоящей меткой, а помечается
#     в маске ok=False и затем исключается из обучения и оценки.
RENDER_TAG = (f"views={NUM_VIEWS};elev={ELEVATION_DEG};up={UP_AXIS};size={IMG_SIZE};"
              f"ss={SUPERSAMPLE};dist={CAM_DIST};light={K_AMBIENT},{K_DIFFUSE},{K_SPECULAR},{SHININESS}")


def build_cache(dataframe, data_root, cache_path):
    """Возвращает (cache, ok): cache — memmap uint8 [N, V, H, W], ok — bool [N] (меш отрендерен успешно)."""
    meta_path = cache_path.replace('.npy', '_meta.npz')
    paths = dataframe['object_path'].to_numpy(dtype=str)

    if os.path.exists(cache_path) and os.path.exists(meta_path):
        meta = np.load(meta_path)
        if (str(meta['render_tag']) == RENDER_TAG and len(meta['paths']) == len(paths)
                and (meta['paths'] == paths).all()):
            print(f"Загрузка кэша: {cache_path}")
            return np.load(cache_path, mmap_mode='r'), meta['ok']
        print(f"Кэш устарел (изменились данные или параметры рендера), строим заново: {cache_path}")

    print(f"Построение кэша ({len(dataframe)} объектов x {NUM_VIEWS} видов) -> {cache_path}")
    # Пишем во временный файл и переименовываем только в конце: если прервать построение,
    # недописанный кэш не будет принят за готовый.
    tmp_path = cache_path + '.tmp'
    cache = np.lib.format.open_memmap(tmp_path, mode='w+', dtype=np.uint8,
                                      shape=(len(dataframe), NUM_VIEWS, IMG_SIZE, IMG_SIZE))
    ok = np.ones(len(dataframe), dtype=bool)
    for i, p in enumerate(tqdm(paths, desc="Render")):
        fpath = os.path.join(data_root, p)
        try:
            verts, faces = read_off(fpath)
            verts = normalize_mesh(verts, faces)
            cache[i] = render_views(verts, faces)
        except Exception as e:
            print(f"  ошибка {fpath}: {e}")
            cache[i] = 255                               # белые картинки; объект будет исключён по маске ok
            ok[i] = False
    cache.flush()
    del cache                                            # закрываем файл перед переименованием (важно на Windows)
    os.replace(tmp_path, cache_path)
    np.savez(meta_path, paths=paths, ok=ok, render_tag=RENDER_TAG)
    return np.load(cache_path, mmap_mode='r'), ok


# =============================================================================
#  БЛОК D. DATASET (берёт готовые картинки из кэша)
# =============================================================================
class ModelNet10Views(Dataset):
    """Один элемент датасета = ОДИН 3D-объект = пачка из V его видов [V, H, W] (uint8) + метка.

    indices — номера строк кэша, входящих в эту выборку. Через них делается и разбиение
    train/validation, и исключение объектов, которые не удалось отрендерить."""
    def __init__(self, cache, labels, indices, augment=False):
        self.cache = cache          # memmap uint8 [N, V, H, W]
        self.labels = labels        # np.ndarray [N] int64
        self.indices = indices      # np.ndarray [M] — какие объекты входят в выборку
        self.augment = augment      # True только для train

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        views = np.array(self.cache[i])                  # копия из memmap в память: [V, H, W]
        if self.augment:
            views = self._augment(views)
        return torch.from_numpy(views), torch.tensor(self.labels[i], dtype=torch.long)

    def _augment(self, views):
        # Аналог поворота/шума из PointNet для картинок — зеркальное отражение по горизонтали.
        # Отражаем СРАЗУ ВСЕ виды объекта: это эквивалентно тому, что нам показали зеркальную
        # копию объекта (зеркальный стул — всё ещё стул). Переставлять виды местами смысла нет:
        # view-pooling (max) и так не зависит от их порядка.
        if random.random() < 0.5:
            views = views[:, :, ::-1].copy()
        return views


# Метки классов для train/test в виде numpy-массивов (нужны Dataset'у).
labels_train = df_train['class'].map(class_to_idx).to_numpy(dtype=np.int64)
labels_test  = df_test['class'].map(class_to_idx).to_numpy(dtype=np.int64)

# Строим/грузим кэши отдельно для train и test.
cache_train, ok_train = build_cache(df_train, DATA_ROOT,
                                    os.path.join(DATA_ROOT, f'cache_views_train_{NUM_VIEWS}x{IMG_SIZE}.npy'))
cache_test, ok_test   = build_cache(df_test, DATA_ROOT,
                                    os.path.join(DATA_ROOT, f'cache_views_test_{NUM_VIEWS}x{IMG_SIZE}.npy'))
print(f"Не удалось отрендерить: train {int((~ok_train).sum())}, test {int((~ok_test).sum())} "
      f"(эти объекты исключены)")

# Индексы объектов, пригодных к использованию.
idx_train_all = np.where(ok_train)[0]
idx_test      = np.where(ok_test)[0]

# Отделяем validation от train (со стратификацией: доли классов в обеих частях одинаковы).
# По validation выбираем лучшую эпоху, а test трогаем один раз — в самом конце (блок I).
if VAL_FRACTION > 0:
    idx_train, idx_val = train_test_split(idx_train_all, test_size=VAL_FRACTION, random_state=SEED,
                                          stratify=labels_train[idx_train_all])
    idx_train, idx_val = np.sort(idx_train), np.sort(idx_val)
else:
    idx_train = idx_train_all

train_dataset = ModelNet10Views(cache_train, labels_train, idx_train, augment=True)
test_dataset  = ModelNet10Views(cache_test,  labels_test,  idx_test,  augment=False)
if VAL_FRACTION > 0:
    val_dataset = ModelNet10Views(cache_train, labels_train, idx_val, augment=False)
else:
    val_dataset = test_dataset
    print("VAL_FRACTION=0: лучшая эпоха выбирается по test (как в программах PointNet).")
print(f"Объектов: train {len(train_dataset)} | val {len(val_dataset)} | test {len(test_dataset)}")

# DataLoader. persistent_workers/prefetch_factor имеют смысл только при num_workers>0.
def make_loader(dataset, shuffle):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=True,
                      persistent_workers=(NUM_WORKERS > 0),
                      prefetch_factor=(2 if NUM_WORKERS > 0 else None))

train_loader = make_loader(train_dataset, shuffle=True)
val_loader   = make_loader(val_dataset,   shuffle=False)
test_loader  = make_loader(test_dataset,  shuffle=False)

# --- КОНТРОЛЬ ОРИЕНТАЦИИ ДАННЫХ (до обучения!) --------------------------------
# Сохраняем «контактный лист»: по одному объекту каждого класса, все NUM_VIEWS видов в строку.
# Посмотрите на него ДО того, как тратить время на обучение: объекты должны стоять
# вертикально (стул — на ножках, монитор — экраном вбок, а не вверх), камера смотрит
# немного сверху и обходит объект по кругу. Если это не так — исправьте UP_AXIS (см. п. 2).
fig, axes = plt.subplots(NUM_CLASSES, NUM_VIEWS, figsize=(1.3 * NUM_VIEWS, 1.3 * NUM_CLASSES),
                         squeeze=False)
for c in range(NUM_CLASSES):
    of_class = idx_train_all[labels_train[idx_train_all] == c]     # объекты класса c
    for k in range(NUM_VIEWS):
        ax = axes[c, k]
        if len(of_class) > 0:
            ax.imshow(cache_train[of_class[0], k], cmap='gray', vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        if k == 0:
            ax.set_ylabel(classes[c], rotation=0, ha='right', va='center', fontsize=9)
        if c == 0:
            ax.set_title(f"{int(round(360 * k / NUM_VIEWS))}°", fontsize=9)
fig.suptitle(f"Проверка ориентации: UP_AXIS='{UP_AXIS}', камеры на высоте {ELEVATION_DEG:.0f}°", fontsize=11)
plt.tight_layout()
plt.savefig('mvcnn_views_preview.png', dpi=110)
plt.show(block=False)                                # не останавливаем программу на этом окне
print("Проверьте ориентацию объектов: mvcnn_views_preview.png")


# =============================================================================
#  БЛОК E. МОДЕЛЬ MVCNN
# =============================================================================
class MVCNN(nn.Module):
    """Multi-view CNN для классификации 3D-объектов по их изображениям.

    Обычная классификационная 2D-сеть разрезается на две части, между которыми
    вставляется слой view-pooling:

      [B, V, H, W]  (V видов каждого из B объектов)
        -> «склеиваем» объекты и виды в одну большую пачку картинок [B*V, 3, H, W]
        -> CNN1: свёрточная часть (conv1..conv5). ВЕСА ОБЩИЕ для всех видов —
                 это одна и та же сеть, применённая к каждой картинке      -> [B*V, D]
        -> VIEW-POOLING: поэлементный максимум по V видам                   -> [B, D]
        -> CNN2: полносвязная часть (fc6, fc7, fc8)                         -> [B, num_classes]

    Почему max по видам:
      - это симметричная функция: результат не зависит от порядка видов и от того,
        с какой стороны «начали обход» объекта (та же идея, что Global MaxPool по точкам в PointNet);
      - каждый признак берётся из того вида, где он выражен сильнее всего: ножки стола
        видны сбоку, столешница — сверху, и в общий дескриптор попадает и то, и другое.
    В статье показано, что max работает лучше среднего, а ставить view-pooling лучше всего
    сразу после последнего свёрточного слоя (conv5) — так сделано и здесь.

    Флаг multi_view переключает режим:
      True  — MVCNN: один ответ на объект;
      False — обычная CNN: каждый вид классифицируется отдельно (нужно для этапа 1 обучения)."""
    def __init__(self, num_classes=10, backbone='vgg11', pretrained=True):
        super().__init__()
        weights = 'IMAGENET1K_V1' if pretrained else None
        try:
            net = getattr(torchvision.models, backbone)(weights=weights)
        except Exception as e:                       # например, нет интернета для скачивания весов
            print(f"ВНИМАНИЕ: не удалось загрузить веса ImageNet ({e}).\n"
                  f"          Сеть инициализирована СЛУЧАЙНО — точность будет заметно ниже!")
            net = getattr(torchvision.models, backbone)(weights=None)

        # У vgg11 и alexnet в torchvision одинаковое устройство: features -> avgpool -> classifier.
        self.cnn1 = net.features                     # CNN1: conv1..conv5 (+ReLU, +MaxPool)
        self.avgpool = net.avgpool                   # приводит карту признаков к фикс. размеру (7x7 / 6x6)
        self.cnn2 = net.classifier                   # CNN2: fc6 -> fc7 -> fc8 (+ReLU, +Dropout)
        # Последний слой fc8 выдавал 1000 классов ImageNet — заменяем на наши num_classes.
        # Он единственный инициализируется случайно, всё остальное — предобученное.
        self.cnn2[-1] = nn.Linear(self.cnn2[-1].in_features, num_classes)

        # Среднее и стандартное отклонение ImageNet: сеть обучалась на так нормированных картинках.
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.multi_view = True

    def forward(self, x):                            # x: [B, V, H, W], uint8, значения 0..255
        B, V, H, W = x.shape
        # Подготовка картинок делается на GPU: 0..255 -> 0..1; серая картинка копируется
        # в 3 канала (сеть ждёт RGB) за счёт broadcasting при нормировке.
        x = x.reshape(B * V, 1, H, W).float() / 255.0
        x = (x - self.mean) / self.std               # [B*V, 3, H, W]

        x = self.cnn1(x)                             # [B*V, 512, 7, 7] для vgg11
        x = self.avgpool(x)
        x = torch.flatten(x, 1)                      # [B*V, D], D = 512*7*7 = 25088 для vgg11

        if self.multi_view:
            # VIEW-POOLING: возвращаем размерность видов и берём максимум вдоль неё.
            x = x.view(B, V, -1).max(dim=1)[0]       # [B, D] — единый дескриптор объекта

        x = self.cnn2(x)                             # [B, num_classes] или [B*V, num_classes] (логиты)
        return x


model = MVCNN(num_classes=NUM_CLASSES, backbone=BACKBONE, pretrained=PRETRAINED).to(device)
print(f"Параметров модели: {sum(p.numel() for p in model.parameters()):,}")

if USE_COMPILE:
    try:
        model = torch.compile(model, mode='reduce-overhead')
        print("torch.compile включён")
    except Exception as e:
        print(f"torch.compile не сработал, работаем без него: {e}")

# Loss (CrossEntropy сам применяет softmax внутри). Оптимизатор создаётся в блоке G
# заново для каждого этапа обучения.
criterion = nn.CrossEntropyLoss()


# =============================================================================
#  БЛОК F. ЦИКЛЫ ОБУЧЕНИЯ И ОЦЕНКИ
# =============================================================================
def make_targets(model, labels):
    """Целевые метки под текущий режим модели.
    multi_view=True : один ответ на объект  -> метки как есть [B].
    multi_view=False: один ответ на картинку -> метку объекта повторяем для каждого из V видов [B*V].
    Порядок совпадает с reshape в forward: сначала все виды 1-го объекта, затем 2-го и т.д."""
    return labels if model.multi_view else labels.repeat_interleave(NUM_VIEWS)


def train_one_epoch(model, loader, criterion, optimizer):
    """Одна эпоха обучения: forward -> loss -> backward -> step по всем батчам."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for views, labels in tqdm(loader, desc="Train", leave=False):
        # non_blocking=True позволяет копировать данные на GPU асинхронно.
        views = views.to(device, non_blocking=True)
        targets = make_targets(model, labels.to(device, non_blocking=True))

        optimizer.zero_grad(set_to_none=True)
        if autocast is not None:
            with autocast:                       # forward в bfloat16 (быстрее, память меньше)
                outputs = model(views)
                loss = criterion(outputs, targets)
        else:
            outputs = model(views)
            loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        correct += outputs.max(1)[1].eq(targets).sum().item()
        total += targets.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    """Оценка без градиентов; дополнительно собирает все предсказания и метки
    (нужны для confusion matrix и classification_report в конце)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for views, labels in tqdm(loader, desc="Eval", leave=False):
        views = views.to(device, non_blocking=True)
        targets = make_targets(model, labels.to(device, non_blocking=True))
        if autocast is not None:
            with autocast:
                outputs = model(views)
                loss = criterion(outputs, targets)
        else:
            outputs = model(views)
            loss = criterion(outputs, targets)

        total_loss += loss.item() * targets.size(0)
        preds = outputs.max(1)[1]
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(targets.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


# =============================================================================
#  БЛОК G. ОСНОВНОЙ ЦИКЛ ОБУЧЕНИЯ — ДВА ЭТАПА
# =============================================================================
# Этап 1 (single-view): сеть дообучается как обычный классификатор картинок. Каждый из
#   12 видов — отдельный обучающий пример с меткой своего объекта. Цель — «переучить»
#   фильтры с фотографий ImageNet на серые рендеры 3D-моделей.
#   Метрики на этом этапе считаются ПО КАРТИНКАМ (доля верно распознанных видов).
# Этап 2 (multi-view): включается view-pooling, и та же сеть (с весами после этапа 1)
#   учится принимать решение по всем 12 видам сразу. Метрики — ПО ОБЪЕКТАМ.
# Лучшие веса сохраняются только на этапе 2: итоговая модель — именно MVCNN.
assert STAGE2_EPOCHS >= 1, "нужна хотя бы одна эпоха этапа 2 (иначе это не MVCNN)"
stages = [('1: single-view', False, STAGE1_EPOCHS),
          ('2: multi-view',  True,  STAGE2_EPOCHS)]

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_val_acc = 0.0
epoch = 0                                        # сквозной номер эпохи (для графиков)

for stage_name, multi_view, n_epochs in stages:
    if n_epochs == 0:
        continue
    model.multi_view = multi_view
    # Свежий оптимизатор и scheduler на каждый этап: задача этапа другая, и накопленные
    # Adam'ом статистики градиентов с прошлого этапа только мешали бы.
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # Уменьшаем LR вдвое каждые 5 эпох, чтобы «дотюнить» веса в конце этапа.
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    print(f"\n=== Этап {stage_name} ({n_epochs} эпох; точность считается по "
          f"{'объектам' if multi_view else 'отдельным картинкам'}) ===")
    print(f"{'Ep':<4}{'TrLoss':<9}{'TrAcc':<9}{'VaLoss':<9}{'VaAcc':<9}{'sec':<6}")
    print("-" * 46)

    for _ in range(n_epochs):
        epoch += 1
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)
        scheduler.step()                         # шаг LR-scheduler'а раз в эпоху
        dt = time.time() - t0

        history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss);     history['val_acc'].append(val_acc)

        # Сохраняем веса, когда accuracy на validation улучшилась (только этап 2).
        if multi_view and val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_mvcnn_modelnet10.pth')

        if epoch % PRINT_EVERY == 0:
            print(f"{epoch:<4}{train_loss:<9.4f}{train_acc:<9.4f}"
                  f"{val_loss:<9.4f}{val_acc:<9.4f}{dt:<6.1f}")

print(f"\nЛучшая validation accuracy (этап 2): {best_val_acc:.4f}")


# =============================================================================
#  БЛОК H. ГРАФИКИ ОБУЧЕНИЯ
# =============================================================================
epochs_axis = np.arange(1, len(history['train_loss']) + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(epochs_axis, history['train_loss'], label='Train Loss')
axes[0].plot(epochs_axis, history['val_loss'], label='Val Loss')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].set_title('Loss'); axes[0].grid(True)
axes[1].plot(epochs_axis, history['train_acc'], label='Train Acc')
axes[1].plot(epochs_axis, history['val_acc'], label='Val Acc')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].set_title('Accuracy'); axes[1].grid(True)
# Вертикальная линия — граница этапов. Слева от неё метрики посчитаны по отдельным
# картинкам, справа — по объектам, поэтому на границе кривые делают «ступеньку».
if 0 < STAGE1_EPOCHS < len(epochs_axis):
    for ax in axes:
        ax.axvline(STAGE1_EPOCHS + 0.5, color='gray', linestyle='--',
                   label='этап 1 (по картинкам) | этап 2 (по объектам)')
axes[0].legend(); axes[1].legend()
plt.tight_layout(); plt.savefig('mvcnn_training_history.png', dpi=150); plt.show()


# =============================================================================
#  БЛОК I. ФИНАЛЬНАЯ ОЦЕНКА НА TEST: ОТЧЁТ ПО КЛАССАМ И CONFUSION MATRIX
# =============================================================================
# Загружаем лучшие веса (выбранные по validation) и ЕДИНСТВЕННЫЙ раз оцениваем на test.
model.load_state_dict(torch.load('best_mvcnn_modelnet10.pth', weights_only=True))
model.multi_view = True
test_loss, test_acc, all_preds, all_labels = evaluate(model, test_loader, criterion)

print(f"\nФинальная Test Accuracy: {test_acc:.4f}")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, labels=list(range(NUM_CLASSES)),
                            target_names=classes, zero_division=0))

cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))

# Порог яркости: ячейки темнее порога -> белый текст, светлее -> чёрный.
thresh = cm.max() / 2.0

fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ticks = np.arange(NUM_CLASSES)
ax.set_xticks(ticks); ax.set_yticks(ticks)
ax.set_xticklabels(classes, rotation=45, ha='right')
ax.set_yticklabels(classes)
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
ax.set_title(f'MVCNN: Confusion Matrix  (Test Acc = {test_acc:.2%})')

# Вписываем числа в каждую ячейку.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        txt_color = 'white' if cm[i, j] > thresh else 'black'
        ax.text(j, i, f"{cm[i, j]}", ha='center', va='center', color=txt_color, fontsize=9)

plt.tight_layout()
plt.savefig('mvcnn_confusion_matrix.png', dpi=150)
plt.show()


# =============================================================================
#  БЛОК J. ВИЗУАЛИЗАЦИЯ: исходный .off-меш (слева)  +  12 видов — вход модели (справа)
# =============================================================================
def _set_common_axes(ax, lim):
    """Одинаковый кубический масштаб по всем осям (без сплющивания объекта)."""
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    try:
        ax.set_box_aspect([1, 1, 1])
    except Exception:
        pass
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')


def visualize_prediction(model, dataset, idx, df, data_root=DATA_ROOT, max_faces=8000):
    """Слева рисует исходный меш, справа — все виды, которые получила сеть,
    плюс подпись с истинным классом, предсказанием и уверенностью.
    Здесь же удобно проверить UP_AXIS: на видах объект должен стоять, а не лежать на боку."""
    # --- предсказание модели по пачке видов из кэша ---
    views, label = dataset[idx]                        # [V, H, W] uint8
    model.eval()
    with torch.no_grad():
        out = model(views.unsqueeze(0).to(device)).float()
        prob = F.softmax(out, dim=1)
        conf, pred = prob.max(1)

    # --- читаем исходный меш (номер строки в df берём через dataset.indices) ---
    row = df.iloc[dataset.indices[idx]]
    fp = os.path.join(data_root, row['object_path'])
    verts, faces = read_off(fp)
    verts_n = normalize_mesh(verts, faces)             # та же нормализация, что и при рендере
    # На очень «тяжёлых» мешах ограничиваем число граней, чтобы matplotlib не тормозил.
    if (max_faces is not None) and (len(faces) > max_faces):
        faces = faces[np.random.choice(len(faces), max_faces, replace=False)]
    polys = verts_n[faces]                             # [F, 3, 3] — треугольники

    # --- фигура: слева 3D-меш, справа сетка видов (4 столбца) ---
    V = views.shape[0]
    n_cols = 4
    n_rows = int(math.ceil(V / n_cols))
    fig = plt.figure(figsize=(6 + 2.2 * n_cols, max(6, 2.2 * n_rows)))
    fig.suptitle(f"True: {idx_to_class[label.item()]}  |  "
                 f"Pred: {idx_to_class[pred.item()]} ({conf.item():.2%})  |  "
                 f"{os.path.basename(fp)}", fontsize=12)
    gs = fig.add_gridspec(n_rows, n_cols + 3)          # первые 3 столбца сетки — под меш

    ax1 = fig.add_subplot(gs[:, :3], projection='3d')
    ax1.add_collection3d(Poly3DCollection(polys, alpha=0.55, facecolor='lightsteelblue',
                                          edgecolor='k', linewidths=0.1))
    _set_common_axes(ax1, 1.0)
    ax1.set_title('Исходный меш .off')

    for k in range(V):
        ax = fig.add_subplot(gs[k // n_cols, 3 + k % n_cols])
        ax.imshow(views[k].numpy(), cmap='gray', vmin=0, vmax=255)
        ax.set_title(f"вид {k + 1}: {int(round(360 * k / V))}°", fontsize=8)
        ax.axis('off')

    plt.tight_layout()
    plt.show()


# Показываем 5 случайных тестовых примеров (передаём df_test, чтобы знать путь к .off).
for i in random.sample(range(len(test_dataset)), min(5, len(test_dataset))):
    visualize_prediction(model, test_dataset, i, df_test)
