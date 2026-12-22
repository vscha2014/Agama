# #
## nice -n 19 ionice -c 3 python Fornax_P21_symm_PCA_w3Sersic.py --no-resume 
## nice -n 19 ionice -c 3 python Fornax_P21_symm_PCA_w3Sersic.py --no-resume --delete-checkpoint --incl=71.85
# --incl=71.85
# # Обычный запуск — с восстановлением из checkpoint (если есть):
# python Fornax_P21_symm_PCA_w3Sersic.py
#
# Запуск с нуля — checkpoint игнорируется, но файл остаётся:
# python Fornax_P21_symm_PCA_w3Sersic.py --no-resume
#
# Запуск с нуля — checkpoint удаляется физически:
# python Fornax_P21_symm_PCA_w3Sersic.py --no-resume --delete-checkpoint
#
import datetime
import requests
import subprocess
import os
import hashlib
import argparse
import numpy
import torch
torch.set_num_threads(1) # Ограничение intra-op потоков PyTorch
torch.set_num_interop_threads(1) # Ограничение inter-op потоков PyTorch
#import re
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pickle
import socket
import contextlib
import glob
import signal
import time
import zipfile
from orblib_storage import Store, StorageStop, LibraryBusy, HashingWriter, atomic_bytes
from losvd_velocity_errors import kernels_for, VelocityResponse

# BoTorch / GPyTorch
from botorch.models import SingleTaskGP
from botorch.models.transforms.input  import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.constraints import GreaterThan

# Получаем имя хоста для суффикса файлов
# hostname_proc = socket.gethostname()
# В самом начале скрипта, после импортов и определения hostname_proc:
parser = argparse.ArgumentParser(description='Schwarzschild orbit modelling', allow_abbrev=False)
parser.add_argument('--no-resume', action='store_true',
                    help='Запустить расчёт с нуля, игнорируя checkpoint')
parser.add_argument('--delete-checkpoint', action='store_true',
                    help='Удалить checkpoint перед запуском')
parser.add_argument('--incl', type=float, default=None,
                    help='Угол наклонения галактики в градусах (например: --incl 90.0)')
# В блоке argparse добавить аргумент --suffix:
parser.add_argument('--suffix', type=str, default=None,
                    help='Суффикс для файлов результатов '
                         '(например: p0, p1). '
                         'По умолчанию используется hostname_p0.')
parser.add_argument('--n_threads', type=int, default=None,
                    help='Число потоков OpenMP для AGAMA')
parser.add_argument('--init-from-pa468', dest='seed_from_pa468',
                    action='store_true',
                    help='Использовать архивные файлы 4UpsBoTorch_PCA_PA46.8_Sersic_* '
                         'как источник НАЧАЛЬНЫХ точек (penalty пересчитывается '
                         'с корректной геометрией). Penalty из этих файлов НЕ '
                         'попадают в PCA-модель напрямую.')
# --- Параметры эксперимента (новый скрипт) ---
parser.add_argument('--no-double', action='store_true',
                    help='ОТКЛЮЧИТЬ удвоение данных (X,Y,vl)->(-X,-Y,-vl). '
                         'По умолчанию удвоение включено (как в проде).')
parser.add_argument('--n-bin', dest='n_bin', type=int, default=None,
                    help='Число звёзд на апертуру (разбиение). По умолчанию 250 (legacy); в режимах '
                         '--data-sym none/point/bi по умолчанию подбирается по --n-apertures.')
parser.add_argument('--gh-id', dest='gh_id', type=int, default=0, choices=(0, 1, 2, 3, 4),
                    help='Определение наблюдательных GH-ограничений (Q34/Q35): '
                         '0 = номинал (данные бинирует модельный Target symmetry=t, '
                         'шум дубля независим); 1 = Target данных symmetry=n, шум дубля '
                         '= минус шум оригинала, модельные Target t (библиотеки gh_id=0 '
                         'пригодны); 2 = как 1, но и модельные Target n (свои матрицы, '
                         'без --save/--reuse/--stream-orblib); 3 = как 0, но с парным '
                         'шумом дубля (только Q35; библиотеки gh_id=0 пригодны); 4 = данные как 3, '
                         'модельные Target a (свои матрицы, без --save/--reuse/--stream-orblib).')
parser.add_argument('--data-sym', dest='data_sym', default='legacy',
                    choices=('legacy', 'none', 'point', 'bi'),
                    help='Симметризация наблюдений (DECISIONS 2026-11-15). legacy = удвоение + Target '
                         'данных по gh_id (как в проде). none/point/bi — свёртка звёзд в картинной '
                         'плоскости (u,w,v) -> none: без изменений; point: (|u|, sgn(u)w, sgn(u)v); '
                         'bi: (|u|,|w|, sgn(u)v); Target данных symmetry=n, gamma=0, каждая звезда '
                         'один раз, апертура = объединение зеркальных многоугольников.')
parser.add_argument('--model-sym', dest='model_sym', default=None, choices=('t', 'a', 'n'),
                    help='symmetry модельных Target (обязателен при --data-sym none/point/bi; '
                         'в legacy задаётся gh_id).')
parser.add_argument('--target-gamma', dest='target_gamma', default=None, choices=('posang', 'zero'),
                    help='gamma LOSVD Target: posang = posang-90 (legacy, апертуры повёрнуты на 47.7° '
                         'от осей галактики, Q38), zero = апертуры по осям. По умолчанию posang '
                         'в legacy и zero (обязательно) в новых режимах.')
parser.add_argument('--n-apertures', dest='n_apertures', type=int, default=25,
                    help='Новые режимы без --n-bin: n_bin подбирается так, чтобы апертур было '
                         'столько (по умолчанию 25).')
parser.add_argument('--rings', dest='rings', default='greedy', choices=('greedy', 'quantile'),
                    help='Новые режимы: радиальные кольца секторов. greedy = по n_bin звёзд от центра, '
                         'остаток < n_bin/2 сливается с последним кольцом (по умолчанию); quantile = '
                         'k = round(W_сектора/n_bin) колец равного веса по квантилям, n_bin подбирается '
                         'по --n-apertures с наименьшим разбросом весов апертур.')
parser.add_argument('--r-max', dest='r_max', default=None,
                    help='Новые режимы: отсечка звёзд по эллиптическому радиусу, кпк (по умолчанию '
                         '2.1, как в legacy); none = без отсечки.')
parser.add_argument('--ser-id', dest='ser_id', type=int, default=1,
                    help='Набор параметров Серсика. 1 = номинал: scaleRadius AGAMA = R_e = 20.1′ '
                         '(проекционный радиус половинной массы; DECISIONS 2026-11-22). 0 = прежнее '
                         'ошибочное 16.4′ (r_s статьи как R_e) — отвергается; >1 — возмущения (future).')
parser.add_argument('--save-orblib', action='store_true',
                    help='Сохранять библиотеку орбит (matrices+ic) для каждой модели '
                         '(savez_compressed, локально в --orblib-dir).')
parser.add_argument('--orblib-dir', dest='orblib_dir', type=str, default='orblib',
                    help='Каталог для файлов библиотек орбит. По умолчанию ./orblib.')
parser.add_argument('--reuse-orblib', action='store_true',
                    help='Переиспользовать сохранённые библиотеки орбит: перед '
                         'agama.orbit искать .npz в --orblib-dir по контент-ключу '
                         '(ТОЛЬКО локальные файлы, без сети). По умолчанию ВЫКЛ.')
parser.add_argument('--Q1', action='store_true',
                    help='Фиксировать Q=1 и искать gh, rh, rho0 при штатном '
                         'удвоении d1; запись в Q1d1, чтение общей истории d1/Q1d1 '
                         'с фильтром Q=1. Несовместимо с --no-double.')
parser.add_argument('--stream-orblib', action='store_true',
                    help='Управляемая очередь библиотек; требует фонового загрузчика launcher.')
parser.add_argument('--offline', action='store_true',
                    help='Без rclone/Яндекс.Диска: история читается и пишется только '
                         'локально (ntfy остаётся). Несовместимо с --stream-orblib.')
parser.add_argument('--pot-lmax', dest='pot_lmax', type=int, default=4,
                    help='Максимальный порядок гармоник lmax мультипольного потенциала (по умолчанию 4).')
parser.add_argument('--pot-ngrid', dest='pot_ngrid', type=int, default=23,
                    help='Число радиальных узлов gridSizeR мультипольного потенциала (по умолчанию 23).')
parser.add_argument('--l24', action='store_true',
                    help='Уточнённый мультипольный потенциал N=184, lmax=24 (эквивалентно --pot-lmax=24 --pot-ngrid=184).')
parser.add_argument('--velocity-errors', choices=('none', 'mixture'),
                    help='model LOSVD response after velocity scaling (sky-plane: mixture, legacy: none)')
args = parser.parse_args()
Q1 = args.Q1
OFFLINE = args.offline
POT_LMAX = 24 if args.l24 else int(args.pot_lmax)
POT_NGRID = 184 if args.l24 else int(args.pot_ngrid)
if POT_LMAX < 0 or (POT_LMAX % 2) != 0 or POT_NGRID < 4:
    parser.error('--pot-lmax должен быть чётным >= 0, --pot-ngrid >= 4')
POT_TAG = '' if (POT_LMAX, POT_NGRID) == (4, 23) else f'_l{POT_LMAX}n{POT_NGRID}'
if Q1 and args.no_double:
    parser.error('--Q1 требует удвоения d1; уберите --no-double')
if OFFLINE and args.stream_orblib:
    parser.error('--offline несовместим с --stream-orblib (доставка библиотек требует rclone)')
DATA_SYM = args.data_sym
VELOCITY_ERRORS = args.velocity_errors or ('none' if DATA_SYM == 'legacy' else 'mixture')
if DATA_SYM == 'legacy' and VELOCITY_ERRORS != 'none':
    parser.error('--velocity-errors mixture requires sky-plane apertures')
SCORE_TAG = '_vemix1' if VELOCITY_ERRORS == 'mixture' else ''
TARGET_GAMMA = args.target_gamma or ('posang' if DATA_SYM == 'legacy' else 'zero')
if DATA_SYM == 'legacy':
    if args.model_sym is not None:
        parser.error('--model-sym только с --data-sym none/point/bi (в legacy модель задаёт --gh-id)')
else:
    if args.model_sym is None:
        parser.error(f'--data-sym {DATA_SYM} требует --model-sym t/a/n')
    if args.gh_id != 0 or args.no_double or Q1 or TARGET_GAMMA != 'zero':
        parser.error(f'--data-sym {DATA_SYM}: без --gh-id/--no-double/--Q1, --target-gamma только zero')
    if args.n_bin is None and args.n_apertures < 2:
        parser.error('--n-apertures >= 2')
if DATA_SYM == 'legacy' and (args.rings != 'greedy' or args.r_max is not None):
    parser.error('--rings/--r-max только с --data-sym none/point/bi (legacy: greedy, r_max=2.1)')
try:
    MAX_R = 2.1 if args.r_max is None else (float('inf') if args.r_max.lower() == 'none' else float(args.r_max))
except ValueError:
    parser.error(f'--r-max: число (кпк) или none, получено {args.r_max!r}')
if not MAX_R > 0:
    parser.error('--r-max > 0')
RINGS = args.rings
if args.gh_id in (2, 4) and (args.save_orblib or args.reuse_orblib or args.stream_orblib):
    parser.error('--gh-id 2/4 меняют модельные матрицы, а метаданные .npz не хранят их symmetry: '
                 'запуск только без --save-orblib/--reuse-orblib/--stream-orblib')

if args.n_threads is not None:
    # Ограничиваем OpenMP ДО импорта agama
    os.environ['OMP_NUM_THREADS']      = str(args.n_threads)
    os.environ['MKL_NUM_THREADS']      = str(args.n_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(args.n_threads)
AGAMA_ORBIT_THREADS = args.n_threads or len(os.sched_getaffinity(0))

# Формируем идентификатор процесса и эксперимента:
# hostname_proc берётся из переменной окружения (передаётся из контейнера)
# suffix переопределяет процесс для параллельных запусков
_hostname_env = os.environ.get('HOSTNAME_SUFFIX', socket.gethostname())
_proc = args.suffix if args.suffix is not None else 'p0'

# --- Параметры эксперимента (отличают НЕсравнимые между собой прогоны) ---
DOUBLE      = not args.no_double and args.data_sym == 'legacy'  # удвоение (X,Y,vl)->(-X,-Y,-vl), как в проде
N_BIN       = args.n_bin if args.n_bin is not None else (250 if DATA_SYM == 'legacy' else None)
#              None = подбирается по N_APERTURES после чтения данных (новые режимы)
N_APERTURES = args.n_apertures if (DATA_SYM != 'legacy' and N_BIN is None) else None
NB_TAG      = f"nb{N_BIN}" if N_APERTURES is None else f"nbA{N_APERTURES}"
GH_ID       = args.gh_id             # определение наблюдательных GH (см. GH_VARIANTS)
SER_ID      = args.ser_id            # 1 = номинальный Серсик (R_e 20.1′); >1 = возмущения (future)
SAVE_ORBLIB = args.save_orblib       # сохранять библиотеку орбит для каждой модели
ORBLIB_DIR  = args.orblib_dir
REUSE_ORBLIB = args.reuse_orblib     # lookup сохранённых библиотек перед agama.orbit
orblib_counter = 0                   # сквозной счётчик сохранённых библиотек орбит
orblib_archived_rebuilds = 0         # архивирована, но локально нет → пересчёт без сохранения

# ser_id=0 — библиотеки/история с scaleRadius = 16.4′ (r_s Wang et al. 2019, ошибочно
# переданный как R_e): несовместимы с номиналом, этим кодом не пишутся и не читаются.
# Пункт 4 (возмущение Серсика, id>1) — задел для дальнейшей доработки; запуск с ним дал бы
# результат, ИДЕНТИЧНЫЙ номиналу, но под другим тегом — это ввело бы в заблуждение.
if SER_ID == 0:
    parser.error('--ser-id 0 (scaleRadius 16.4′ = r_s, переданный как R_e) упразднён: '
                 'номинал ser_id=1, R_e = 20.1′ (DECISIONS 2026-11-22)')
if SER_ID != 1:
    raise NotImplementedError(
        "Возмущение Серсика (ser_id>1) ещё не реализовано. "
        "Идентификатор его резервирует для дальнейшей доработки. "
        "Сейчас запускайте только с ser_id=1.")
SERSIC_RE_ARCMIN = 20.1   # = scaleRst в угловых минутах; пишется в .npz и сверяется при reuse
# gh_id -> (symmetry Target данных, symmetry модельных Target, парный шум дубля).
# gh_id=1/2/3/4 — диагностика Q34/Q35/Q36 (DECISIONS 2026-11-12/13), не одобренное определение.
GH_VARIANTS = {0: ('t', 't', False), 1: ('n', 't', True), 2: ('n', 'n', True), 3: ('t', 't', True),
               4: ('t', 'a', True)}
DATA_SYMMETRY, MODEL_SYMMETRY, PAIRED_BOOT = GH_VARIANTS[GH_ID]
if DATA_SYM != 'legacy':
    DATA_SYMMETRY, MODEL_SYMMETRY, PAIRED_BOOT = 'n', args.model_sym, True
# Метка определения данных/модели в именах истории и ключах библиотек ('' = как раньше).
DSYM_TAG = (f'_ds{DATA_SYM}v1_ms{MODEL_SYMMETRY}' if DATA_SYM != 'legacy' else
            ('_tg0' if TARGET_GAMMA == 'zero' else ''))
# Кольца по квантилям и нештатная отсечка — только метки поверх (по умолчанию имена прежние).
if RINGS == 'quantile':
    DSYM_TAG += '_rq'
if MAX_R != 2.1:
    DSYM_TAG += '_rmaxnone' if MAX_R == float('inf') else f'_rmax{MAX_R:g}'
psf2 = 0.01 if DATA_SYM == 'legacy' else 0.0  # kpc; preserve the historical control
if DATA_SYM != 'legacy':
    DSYM_TAG += f'_psf{psf2:g}'
# Числовой код того же определения для метаданных .npz (пишется только при DSYM_TAG).
DSYM_CODE = (100 * ('legacy', 'none', 'point', 'bi').index(DATA_SYM)
             + 10 * ('t', 'a', 'n').index(MODEL_SYMMETRY) + 10 + int(TARGET_GAMMA == 'zero'))

if SAVE_ORBLIB or REUSE_ORBLIB:
    os.makedirs(ORBLIB_DIR, exist_ok=True)

def orblib_key(Q, gh, rh, rho0, alpha=None, beta=None):
    """Контент-ключ библиотеки орбит: имя .npz и путь в ORBLIB_DIR.
    ЕДИНАЯ точка для save и lookup. Ключ зависит от (Q, gh, rh, rho0,
    incl, DOUBLE, N_BIN, SER_ID, GEOM_HASH); НЕ зависит от gh_id (см.
    комментарий в блоке сохранения) и от hostname.
    GEOM_HASH (сетка gridx/gridy + апертуры sectAPP, см. ниже по коду)
    гарантирует, что любое изменение построения сетки/разбиения на апертуры
    даёт другое имя файла — коллизия со старыми несовместимыми шардами
    исключена по построению, а не отлавливается постфактум при lookup.
    alpha задаётся только в экспериментальном режиме свободной alpha
    (run_local_pca.py --fit-alpha): тогда она входит в хэш с маркером схемы,
    и даже alpha=2 не совпадает с прежними ключами. Явная beta профиля по rh
    имеет отдельный маркер; без явных alpha/beta ключ прежний. Модельные
    Target с symmetry != 't' (gh_id=2/4) дают другие матрицы — свой маркер."""
    _pkey  = f"{Q:.6g}_{gh:.6g}_{rh:.6g}_{rho0:.6g}"
    if alpha is not None:
        _pkey += f"_alpha-v1_{float(alpha)!r}"
    if beta is not None:
        _pkey += f"_beta-v1_{float(beta)!r}"
    if globals().get('MODEL_SYMMETRY', 't') != 't':
        _pkey += f"_msym-v1_{MODEL_SYMMETRY}"
    if globals().get('DSYM_TAG', ''):
        _pkey += f"_dsym-v1{DSYM_TAG}"
    _phash = hashlib.md5(_pkey.encode()).hexdigest()[:10]
    _pot_tag = '' if abs(float(Q) - 1.0) <= 1e-12 else globals().get('POT_TAG', '')
    name = (f"orblib_i{incl:.1f}_d{int(DOUBLE)}_nb{N_BIN}"
            f"_ser{SER_ID}{_pot_tag}_geom{GEOM_HASH}_{_phash}.npz")
    return name, os.path.join(ORBLIB_DIR, name)

# Идентификатор эксперимента: кодирует (1) удвоение, (2) число звёзд/апертуру,
# (3) реализацию GH, (4) реализацию Серсика. incl остаётся столбцом данных и
# фильтруется в коде (как в проде), в имя файла не входит.
_BASE_HISTORY_ID = f"d{int(DOUBLE)}_{NB_TAG}_gh{GH_ID}{DSYM_TAG}{SCORE_TAG}_ser{SER_ID}"
HISTORY_ID = f"d{int(DOUBLE)}_{NB_TAG}_gh{GH_ID}{DSYM_TAG}{SCORE_TAG}{POT_TAG}_ser{SER_ID}"
EXP_ID = f"{'Q1' if Q1 else ''}{HISTORY_ID}"
if Q1 and DOUBLE:
    history_ids = list(dict.fromkeys([_BASE_HISTORY_ID, f"Q1{_BASE_HISTORY_ID}",
                                      HISTORY_ID, f"Q1{HISTORY_ID}"]))
elif DOUBLE and not POT_TAG:
    history_ids = [HISTORY_ID, f"Q1{HISTORY_ID}"]
else:
    history_ids = [HISTORY_ID]

# hostname_proc несёт идентичность эксперимента → ВСЕ производные файлы
# (out/log/checkpoint/diagnose) автоматически изолированы по эксперименту,
# а пулинг PCA объединяет только сравнимые прогоны.
hostname_proc = f"{_hostname_env}_{EXP_ID}_{_proc}"

print(f"Идентификатор процесса: {hostname_proc}")
print(f"Эксперимент: double={DOUBLE}, n_bin={N_BIN}, gh_id={GH_ID}, data_sym={DATA_SYM}, "
      f"model_sym={MODEL_SYMMETRY}, target_gamma={TARGET_GAMMA}, rings={RINGS}, r_max={MAX_R:g}, psf={psf2:g}, "
      f"ser_id={SER_ID}, pot=l{POT_LMAX}n{POT_NGRID}, save_orblib={SAVE_ORBLIB}, "
      f"Q={'1 (fixed)' if Q1 else 'free'}")

RESULTS_DIR = os.environ.get('RESULTS_DIR') or ('../results' if os.path.isdir('../results') else '')
_history_dirs = [''] + ([RESULTS_DIR.rstrip('/') + '/']
                        if RESULTS_DIR and os.path.abspath(RESULTS_DIR) != os.path.abspath('.')
                        else [])

# Файлы своего сервера (не перезаписываются при синке) — того же эксперимента
host_patterns = [
    f"{d}out_{_hostname_env}_{tag}{suffix}.txt"
    for d in _history_dirs for tag in history_ids for suffix in ('', '_p*')
]

# Пул для PCA/синка: все процессы (любой хост) ТОГО ЖЕ эксперимента.
# Разделители '_' в EXP_ID защищают от ложных совпадений (nb250 != nb2500).
storage_patterns = [
    f"{d}out_*_{tag}{suffix}.txt"
    for d in _history_dirs for tag in history_ids for suffix in ('_*', '')
]

# Canonical production history is a prior-only parameter source. Its penalty
# and orbit libraries are never reused by the experimental evaluation.
prior_seed_patterns = [
    f"{d}4UpsBoTorch_PCA_Sersic*.txt"
    for d in _history_dirs
] + ([
    f"{d}out_*_{_BASE_HISTORY_ID}{suffix}.txt"
    for d in _history_dirs for suffix in ('_*', '')
] if POT_TAG and DOUBLE else [])

# Архивные файлы со СТАРОЙ (неверной) геометрией posang=46.8, q_ap=0.7.
# Используются ТОЛЬКО как источник кандидатов-параметров для начальных точек
# (penalty пересчитывается с корректной геометрией). Эти паттерны намеренно
# отделены от storage_patterns/host_patterns, чтобы устаревшие penalty никогда
# не попадали в PCA-модель напрямую. Активируется флагом --init-from-pa468.
seed_patterns = [
    f"{d}4UpsBoTorch_PCA_PA46.8_Sersic_*.txt"
    for d in _history_dirs
]


# Имена файлов несут тег эксперимента.
# out_  — ОСНОВНОЙ файл истории (по строке на модель), его читают параллельные
#         процессы для пулинга PCA.
# log_  — человекочитаемый диагностический лог (_write). Не читается никем
#         для вычислений; полезен для отладки.
UpsFile = f"out_{hostname_proc}.txt"
torchFile_result = f"log_{hostname_proc}.txt"

cutoff_start=2.0

do_resume = not args.no_resume

#TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN', '')   # от @BotFather
#TELEGRAM_CHAT_ID = os.environ.get('TELEGRAM_CHAT_ID', '')    # ваш личный chat_id

# --- Настройка уведомлений ---
NTFY_TOPIC = os.environ.get('NTFY_TOPIC', 'GalaxySchwarzschildFornax')  # ваш уникальный топик
NTFY_SERVER = os.environ.get('NTFY_SERVER', 'https://ntfy.sh')       # или свой сервер
RCLONE_REMOTE = os.environ.get('RCLONE_REMOTE', 'yandex')

import agama

ORBLIB_SAVE_SLOTS = int(os.environ.get('ORBLIB_SAVE_SLOTS', '2'))
orblib_store = (Store(ORBLIB_DIR, int(os.environ.get('ORBLIB_RESERVE_BYTES', '2000000000')),
                      save_slots=ORBLIB_SAVE_SLOTS)
                if args.stream_orblib or (SAVE_ORBLIB and os.environ.get('ORBLIB_LOCAL_STORE') == '1') else None)
if orblib_store is not None and not SAVE_ORBLIB:
    parser.error('--stream-orblib требует --save-orblib')


def check_storage_stop():
    store = globals().get('orblib_store')
    if store is not None:
        store.check_stop()


def log_mem(tag):
    """RSS процесса и MemAvailable хоста — диагностика пиков памяти.

    Пишется в расчётный лог вокруг каждой тяжёлой фазы: после зависания
    2026-09-29 без этих строк нельзя было отличить рост RSS от page-cache.
    """
    try:
        with open('/proc/self/statm') as stream:
            pages = int(stream.read().split()[1])
        rss_mb = pages * os.sysconf('SC_PAGE_SIZE') / 1e6
    except (OSError, IndexError, ValueError):
        rss_mb = float('nan')
    available_mb = float('nan')
    try:
        with open('/proc/meminfo') as stream:
            for line in stream:
                if line.startswith('MemAvailable:'):
                    available_mb = float(line.split()[1]) / 1e3
                    break
    except (OSError, IndexError, ValueError):
        pass
    print(f"  [mem] {tag}: rss={rss_mb:.0f} MB available={available_mb:.0f} MB", flush=True)


# Блок построчной конвертации при записи .npz: ~8 MB на блок, поэтому пик
# памяти писателя не зависит от numOrbits.
_NPZ_BLOCK_BYTES = 8 * 1024 * 1024


def write_orblib_npz(stream, matrices, ic, inttime, scalars,
                     block_bytes=_NPZ_BLOCK_BYTES):
    """Записать библиотеку орбит в .npz без полной float64-копии матриц.

    Прежний путь (`numpy.savez_compressed(**{...astype(float64)})`) держал в
    памяти float64-дубликаты matrix_dens/matrix_kinem рядом с живыми float32
    оригиналами (~1.14 GB на процесс при numOrbits=100000). Здесь большие
    матрицы пишутся блоками строк: заголовок .npy объявляет '<f8', а данные
    конвертируются по ~8 MB за раз. Набор имён членов архива и их dtype
    совпадают с прежним форматом, поэтому старые файлы остаются читаемыми тем
    же кодом, а новые — прежними читателями.
    """
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name, value in matrices.items():
            array = numpy.asarray(value)
            row_bytes = max(1, 8 * int(numpy.prod(array.shape[1:], dtype=numpy.int64)))
            rows = max(1, block_bytes // row_bytes)
            with archive.open(name + '.npy', 'w', force_zip64=True) as member:
                numpy.lib.format.write_array_header_1_0(
                    member, dict(descr='<f8', fortran_order=False, shape=array.shape))
                for start in range(0, array.shape[0], rows):
                    member.write(numpy.ascontiguousarray(
                        array[start:start + rows], dtype=numpy.float64).tobytes())
        # ic/inttime маленькие (~3 MB вместе) — пишутся целиком, но с явным
        # float64: metadata() требует '<f8' для них.
        for name, value in (('ic', ic), ('inttime', inttime)):
            with archive.open(name + '.npy', 'w') as member:
                numpy.lib.format.write_array(
                    member, numpy.asarray(value, dtype=numpy.float64), allow_pickle=False)
        for name, value in scalars.items():
            with archive.open(name + '.npy', 'w') as member:
                numpy.lib.format.write_array(member, numpy.asarray(value), allow_pickle=False)


def note_archived_rebuild(name, local_exists):
    # Библиотека уже в облаке (есть receipt), но локальной пригодной копии нет:
    # оценка интегрируется заново, а результат НЕ сохраняется (archive-first-wins).
    global orblib_archived_rebuilds
    orblib_archived_rebuilds += 1
    print(f"  [orblib] ВНИМАНИЕ: {name} archived but not local "
          f"(local_exists={local_exists}) → reintegration, result not stored "
          f"(#{orblib_archived_rebuilds} in this process)", flush=True)


def completed_point(params):
    if globals().get('orblib_store') is None:
        return False
    files = {path for pattern in storage_patterns + host_patterns for path in glob.glob(pattern)}
    for path in files:
        context = None
        try:
            stream = open(path, errors='replace')
        except FileNotFoundError:
            continue
        with stream:
            valid_contexts = {globals().get('EVALUATION_CONTEXT')}
            if abs(float(params['Q']) - 1.0) <= 1e-12 and globals().get('_BASE_EVALUATION_CONTEXT'):
                valid_contexts.add(globals().get('_BASE_EVALUATION_CONTEXT'))
            for line in stream:
                if line.startswith('# storage-context '):
                    context = line.split()[-1]
                if line.startswith('#') or (context is not None and context not in valid_contexts):
                    continue
                try:
                    row = numpy.array([float(v) for v in line.split()[:7]])
                except ValueError:
                    continue
                if (len(row) == 7 and numpy.isfinite(row).all() and row[5] > 0
                        and 0 <= row[6] < 1e5 and abs(row[0] - incl) < 1e-8
                        and numpy.allclose(row[1:5], [params[n] for n in ('Q', 'gh', 'rh', 'rho0')],
                                           rtol=1e-12, atol=1e-12)):
                    return True
    return False


def save_initial_checkpoint():
    path = f'checkpoint_{hostname_proc}.pkl'
    if os.path.exists(path):
        with open(path, 'rb') as stream:
            previous = pickle.load(stream)
        if do_resume and previous.get('phase', 'turbo') == 'turbo':
            return
    rows = []
    if os.path.exists(UpsFile):
        with open(UpsFile) as stream:
            rows = [line for line in stream if line.strip() and not line.startswith('#')]
    state = dict(phase='initial', q1=Q1, incl=incl, hostname_proc=hostname_proc,
                 history_rows=rows, rng_state=proc_rng.bit_generator.state,
                 evaluation_context=EVALUATION_CONTEXT, timestamp=datetime.datetime.now().isoformat())
    atomic_bytes(path, pickle.dumps(state))


checkpoint_for_stop = save_initial_checkpoint


def _handle_stop_signal(number, frame):
    """SIGTERM/SIGINT → штатный путь остановки, а не мгновенная смерть.

    Со store'ом пишем маркер STOP: существующие check_stop()/
    check_storage_stop() превратят его в StorageStop, а верхний обработчик — в
    checkpoint и код выхода 75, который понимает оркестратор. Без store'а
    сохраняем checkpoint напрямую.
    ВАЖНО: сигнал, пришедший внутри длинного C-вызова (agama.orbit,
    agama.solveOpt), обрабатывается только после его возврата — поэтому
    оркестратор даёт контейнеру grace-период (docker stop -t ...).
    """
    name = signal.Signals(number).name
    store = globals().get('orblib_store')
    print(f'Получен {name}: инициирована штатная остановка', flush=True)
    if store is not None:
        store.stop(f'signal {name} from controller')
        return
    try:
        checkpoint_for_stop()
    finally:
        raise SystemExit(75)


for _stop_signal in (signal.SIGTERM, signal.SIGINT):
    signal.signal(_stop_signal, _handle_stop_signal)


def send_ntfy(message, title='Galaxy Calc', priority='default', tags=None):
    """
    Отправка push-уведомления через ntfy.sh.
    priority: min, low, default, high, urgent
    tags: список эмодзи-тегов, например ['rocket'], ['warning']
    Документация: https://docs.ntfy.sh
    """
    if globals().get('orblib_store') is not None and orblib_store.stopped():
        return
    url = f"{NTFY_SERVER}/{NTFY_TOPIC}"
    headers = {
        'Title': title.encode('utf-8'),
        'Priority': priority,
        'Content-Type': 'text/plain; charset=utf-8',
    }
    if tags:
        headers['Tags'] = ','.join(tags)
    
    try:
        requests.post(
            url,
            data=message.encode('utf-8'),
            headers=headers,
            timeout=10
        )
    except Exception as e:
        print(f"ntfy недоступен: {e}")

def send_notification(message, title='Galaxy Calc',
                      priority='default', tags=None, silent=False):
    """
    Универсальная функция уведомлений.
    Пробует ntfy, при ошибке — пишет только в лог.
    """
    # ntfy не имеет режима silent, но можно снизить priority
    if silent:
        priority = 'min'
    
    send_ntfy(message, title=title, priority=priority, tags=tags)


# --- Угол наклонения: из командной строки или по умолчанию ---
_incl_default = 90.0
if args.incl is not None:
    # Проверка допустимого диапазона
    if not (0.0 < args.incl <= 90.0):
        raise ValueError(
            f"Недопустимое значение incl={args.incl}. "
            f"Допустимый диапазон: (0, 90] градусов."
        )
    incl = args.incl
    print(f"Угол наклонения задан из командной строки: incl={incl}")
else:
    incl = _incl_default
    print(f"Угол наклонения по умолчанию: incl={incl}")

# https://ui.adsabs.harvard.edu/abs/2022MNRAS.515L...1W/abstract
D_O22 = 143 # ± 3 kpc
D = D_O22

#incl      = 90.0
beta      = incl * numpy.pi/180
alpha     = 0.0 
posang    = 42.3   # Sersic, Wang et al. 2019 (https://doi.org/10.3847/1538-4357/ab31a9), 42.3 +/- 0.2 deg; old 46.8 = Battaglia et al. 2006
gamma2 =  (posang - 90.0) * numpy.pi/180
q_ap      = 1 - 0.31   # 1 - Ellipticity, Wang et al. 2019 (Ellipticity = 0.31 +/- 0.002); old 0.7

sinbeta = numpy.sin(beta)
cosbeta = numpy.cos(beta)
singamma=numpy.sin(gamma2)
cosgamma=numpy.cos(gamma2)
q_ap2   = q_ap**2
axRZst  = (q_ap2 - cosbeta**2)**0.5/sinbeta

#P21 = numpy.loadtxt('/home/gala/Agama/py/table3.dat')
P21 = numpy.loadtxt(
    os.environ.get('AGAMA_TABLE3', 
                   os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                'table3.dat'))
)

P21_ra = 39.9583
P21_de = -34.4997
P21_vl = 54.7

vscale = (2*6.67/3.086)**0.5
P21_vl = P21_vl/vscale
P21[:,5] = P21[:,5]/vscale
P21[:,6] = P21[:,6]/vscale
P21=P21[numpy.where(P21[:,9]>0)[0],:]

# --- Симметризация наблюдений в картинной плоскости (--data-sym none/point/bi) ---
# u = x (большая ось изображения), w = y_ (малая), v = vl - v_sys. Допустимые симметрии
# спроецированной LOSVD (DECISIONS 2026-11-15): точечная (u,w,v)->(-u,-w,-v) у любой центрально
# симметричной модели; у аксиальной z-симметричной равновесной модели ещё (-u,w,-v) и (u,-w,v)
# при любом наклонении. Звёзды не копируются: апертура задаётся в области свёртки и
# представлена объединением своих зеркальных образов; LOSVD образа с обращённой скоростью
# (sv=-1) переворачивается по оси v. Так данные и модель сворачиваются одним оператором.
FOLD_IMAGES = {   # (знак u, знак w, знак v) зеркальных образов базовой апертуры
    'none':  ((1, 1, 1),),
    'point': ((1, 1, 1), (-1, -1, -1)),
    'bi':    ((1, 1, 1), (-1, 1, -1), (1, -1, 1), (-1, -1, -1)),
}
# Секторы по эллиптическому углу t = atan2(w/q_ap, u) в области свёртки; [1] — вдоль большой
# оси, [3] — вдоль малой (ими задаётся шаг сетки, как в legacy). none = 8 секторов legacy.
FOLD_SECTORS = {
    'none':  tuple(((i - 1.5) * numpy.pi / 4, (i - 0.5) * numpy.pi / 4) for i in range(1, 9)),
    'point': ((-numpy.pi / 8, numpy.pi / 8), (numpy.pi / 8, 3 * numpy.pi / 8),
              (3 * numpy.pi / 8, numpy.pi / 2), (-numpy.pi / 2, -3 * numpy.pi / 8),
              (-3 * numpy.pi / 8, -numpy.pi / 8)),
    'bi':    ((0.0, numpy.pi / 8), (numpy.pi / 8, 3 * numpy.pi / 8), (3 * numpy.pi / 8, numpy.pi / 2)),
}


def fold_stars(uw, mode):
    """Свёрнутые координаты звёзд и знак скорости: point (|u|, sgn(u)w), bi (|u|,|w|); sgn(0)=+1."""
    u, w = numpy.asarray(uw, dtype=float).T
    su = numpy.where(u < 0, -1.0, 1.0)
    if mode == 'none':
        return numpy.column_stack((u, w)), numpy.ones_like(u)
    if mode == 'point':
        return numpy.column_stack((su * u, su * w)), su
    if mode == 'bi':
        return numpy.column_stack((numpy.abs(u), numpy.abs(w))), su
    raise ValueError(f'unknown data symmetry {mode!r}')


def sector_index(uw_folded, mode, q_ap):
    """Номер сектора FOLD_SECTORS[mode] для свёрнутых координат. Секторы примыкают друг к другу и
    покрывают область свёртки; угол сводится в неё (none: период 2pi), края — по ближайшему."""
    u, w = numpy.asarray(uw_folded, dtype=float).T
    sectors = FOLD_SECTORS[mode]
    order = sorted(range(len(sectors)), key=lambda k: sectors[k][0])
    lower = numpy.array([sectors[k][0] for k in order])
    t = numpy.arctan2(w / q_ap, u)
    if mode == 'none':
        t = numpy.mod(t - lower[0], 2 * numpy.pi) + lower[0]
    position = numpy.clip(numpy.searchsorted(lower, t, side='right') - 1, 0, len(order) - 1)
    return numpy.asarray(order)[position]


def quantile_ring_counts(sector_weights, n_bin, n_apertures=None):
    """Число колец секторов для rings=quantile: k = round(W/n_bin) или, при заданном n_apertures,
    n_apertures-1 колец, распределённых пропорционально W методом наибольших остатков (k >= 1)."""
    w = numpy.asarray(sector_weights, dtype=float)
    if n_apertures is None:
        return numpy.maximum(1, numpy.round(w / n_bin)).astype(int)
    total = int(n_apertures) - 1
    if total < len(w):
        raise RuntimeError(f'n_apertures={n_apertures}: меньше одного кольца на сектор ({len(w)} секторов)')
    quota = total * w / w.sum()
    k = numpy.maximum(1, numpy.floor(quota)).astype(int)
    while k.sum() < total:
        k[numpy.argmax(quota - k)] += 1
    while k.sum() > total:
        k[numpy.argmin(numpy.where(k > 1, quota - k, numpy.inf))] -= 1
    return k


def partition_folded(uw, prob, mode, n_bin, q_ap, max_r, rings='greedy', n_apertures=None):
    """Апертуры в области свёртки: центральная (первые n_bin звёзд по эллиптическому радиусу, как
    в legacy) и радиальные кольца каждого сектора с границами по звёздам ЭТОГО сектора.
    greedy: кольца по n_bin звёзд, остаток < n_bin/2 сливается с предыдущим кольцом;
    quantile: кольца равного веса по квантилям, их число — quantile_ring_counts (W — вес сектора
    вне центра). Веса — prob реальных звёзд."""
    folded, _ = fold_stars(uw, mode)
    prob = numpy.asarray(prob, dtype=float)
    r = numpy.sqrt(folded[:, 0] ** 2 + folded[:, 1] ** 2 / q_ap ** 2)
    order = numpy.argsort(r, kind='stable')
    order = order[r[order] < max_r]
    cum = numpy.cumsum(prob[order])
    first_out = int(numpy.searchsorted(cum, n_bin - 1, side='right')) + 1   # legacy: > n_bin-1 закрывает
    if first_out >= len(order):
        raise RuntimeError(f'n_bin={n_bin}: центральная апертура вбирает все звёзды')
    central = 0.5 * (r[order[first_out - 1]] + r[order[first_out]])
    sectors = sector_index(folded, mode, q_ap)
    bounds, counts, weights = [], [len(order[:first_out])], [float(prob[order[:first_out]].sum())]
    aperture_members = [order[:first_out]]
    rest = order[first_out:]
    sector_members = [rest[sectors[rest] == k] for k in range(len(FOLD_SECTORS[mode]))]
    for k, members in enumerate(sector_members):
        if len(members) == 0:
            raise RuntimeError(f'сектор {k} режима {mode}: нет звёзд вне центральной апертуры '
                               f'при n_bin={n_bin}')
    if rings == 'quantile':
        ring_counts = quantile_ring_counts([prob[m].sum() for m in sector_members], n_bin, n_apertures)
    for k, members in enumerate(sector_members):
        if rings == 'quantile':
            cum_s = numpy.cumsum(prob[members])
            n_rings = int(ring_counts[k])
            cuts = numpy.searchsorted(cum_s, cum_s[-1] * numpy.arange(1, n_rings) / n_rings, side='right')
            if len(cuts) and (cuts[0] < 1 or cuts[-1] > len(members) - 1 or numpy.any(numpy.diff(cuts) < 1)):
                raise RuntimeError(f'сектор {k} режима {mode}: кольца по квантилям вырождены при n_bin={n_bin}')
            groups = numpy.split(members, cuts)
            edges = [central] + [0.5 * (r[members[c - 1]] + r[members[c]]) for c in cuts]
        else:
            edges, groups, acc, current = [central], [], 0.0, []
            for j, star in enumerate(members):
                if acc > n_bin - 1:
                    edges.append(0.5 * (r[members[j - 1]] + r[star]))
                    groups.append(current)
                    acc, current = 0.0, []
                acc += prob[star]
                current.append(star)
            groups.append(current)
            if len(groups) > 1 and prob[groups[-1]].sum() < 0.5 * n_bin:
                last = groups.pop()
                groups[-1] = groups[-1] + last
                edges.pop()
        edges.append(r[members[-1]] + 0.01)
        bounds.append(edges)
        counts.append(len(members))
        weights.extend(float(prob[g].sum()) for g in groups)
        aperture_members.extend(numpy.asarray(g, dtype=int) for g in groups)
    return dict(central=central, bounds=bounds, counts=counts, aperture_weights=weights, members=aperture_members,
                n_apertures=1 + sum(len(b) - 1 for b in bounds))


def choose_n_bin(uw, prob, mode, q_ap, max_r, n_apertures, rings='greedy'):
    """greedy: наибольший n_bin, дающий ровно n_apertures апертур (иначе ближайшее число апертур);
    quantile: кольца распределяются ровно на n_apertures, n_bin (центр) — с наименьшим разбросом
    весов апертур."""
    total = float(numpy.sum(numpy.asarray(prob)[numpy.hypot(*numpy.asarray(uw).T) < 2 * max_r]))
    best = None
    for n_bin in range(10, int(2 * total / n_apertures) + 2):
        try:
            part = partition_folded(uw, prob, mode, n_bin, q_ap, max_r, rings,
                                    n_apertures if rings == 'quantile' else None)
        except RuntimeError:
            continue
        count = part['n_apertures']
        spread = (max(part['aperture_weights']) - min(part['aperture_weights'])) if rings == 'quantile' else 0.0
        rank = (abs(count - n_apertures), spread, -n_bin)
        if best is None or rank < best[0]:
            best = (rank, n_bin)
    if best is None:
        raise RuntimeError(f'режим {mode}: не удалось подобрать n_bin для {n_apertures} апертур')
    return best[1]


def _arc(t0, t1, q_ap):
    n = max(2, int(round(30 * (t1 - t0) / (numpy.pi / 4)))) + 1
    t = numpy.linspace(t0, t1, n)
    return numpy.column_stack((numpy.cos(t), numpy.sin(t) * q_ap))


def aperture_polygons(partition, mode, q_ap):
    """Базовые многоугольники (в области свёртки): центральная часть эллипса и кольцевые секторы."""
    central = partition['central']
    if mode == 'none':
        polygons = [_arc(0.0, 2 * numpy.pi, q_ap)[:-1] * central]
    elif mode == 'point':
        polygons = [_arc(-numpy.pi / 2, numpy.pi / 2, q_ap) * central]
    else:
        polygons = [numpy.vstack((_arc(0.0, numpy.pi / 2, q_ap) * central, [[0.0, 0.0]]))]
    for (t0, t1), edges in zip(FOLD_SECTORS[mode], partition['bounds']):
        arc = _arc(t0, t1, q_ap)
        for inner, outer in zip(edges[:-1], edges[1:]):
            polygons.append(numpy.vstack((arc * outer, arc[::-1] * inner)))
    return polygons


def mirror_polygons(polygons, mode):
    """Все зеркальные образы (порядок: образ, затем апертура) и знаки скорости образов."""
    images, signs = [], []
    for su, sw, sv in FOLD_IMAGES[mode]:
        for polygon in polygons:
            image = numpy.asarray(polygon) * [su, sw]
            images.append(image[::-1].copy() if su * sw < 0 else image)   # отражение: сохранить обход
        signs.append(sv)
    return images, tuple(signs)


def fold_losvd(values, num_apertures, v_signs):
    """Свернуть LOSVD с зеркальных образов на базовые апертуры: (..., n_img*N*nb) -> (..., N*nb).
    Для образа с sv=-1 B-сплайны по скорости переставляются k -> nb-1-k (симметричная gridv)."""
    if v_signs is None:
        return values
    values = numpy.asarray(values)
    lead = values.shape[:-1]
    cube = values.reshape(lead + (len(v_signs), num_apertures, -1))
    folded = sum(cube[..., i, :, :] if sv > 0 else cube[..., i, :, ::-1] for i, sv in enumerate(v_signs))
    return folded.reshape(lead + (-1,))


sc=numpy.pi*D/180
xy_a2vleP_P21  = numpy.zeros((2 if DOUBLE else 1)*len(P21), 
    dtype=[('x','float64'),('y_','float64'),('a2','float64'),('vl','float64'),('err_v','float64'),('prob','float64'),
           ('src','int64'),('sgn','float64')])   # src/sgn: звезда P21 и знак копии для парного шума (gh_id>=1)
for i in range(len(P21)):
    X = sc*(P21[i,1]-P21_ra)*numpy.cos(P21_de*numpy.pi/180)
    Y = sc*(P21[i,2]-P21_de)
    k0 = 2*i if DOUBLE else i
    xy_a2vleP_P21[k0]['x'] = cosgamma*X - singamma*Y
    xy_a2vleP_P21[k0]['y_'] = singamma*X + cosgamma*Y
    xy_a2vleP_P21[k0]['a2'] = xy_a2vleP_P21[k0]['x']**2 + xy_a2vleP_P21[k0]['y_']**2/q_ap2
    xy_a2vleP_P21[k0]['vl'] = P21[i,5]-P21_vl
    xy_a2vleP_P21[k0]['err_v'] = P21[i,6] 
    xy_a2vleP_P21[k0]['prob'] = P21[i,9]
    xy_a2vleP_P21[k0]['src'], xy_a2vleP_P21[k0]['sgn'] = i, 1.0
    
    # Удвоение данных (симметризация): зеркальная точка (-X,-Y,-vl).
    # Отключается флагом --no-double для оценки смещения результата.
    if DOUBLE:
        k1 = 2*i+1
        xy_a2vleP_P21[k1]['x']  = - xy_a2vleP_P21[k0]['x']
        xy_a2vleP_P21[k1]['y_'] = - xy_a2vleP_P21[k0]['y_'] 
        xy_a2vleP_P21[k1]['a2'] = xy_a2vleP_P21[k0]['a2'] 
        xy_a2vleP_P21[k1]['vl'] = - xy_a2vleP_P21[k0]['vl']
        xy_a2vleP_P21[k1]['err_v'] = xy_a2vleP_P21[k0]['err_v'] 
        xy_a2vleP_P21[k1]['prob']  = xy_a2vleP_P21[k0]['prob']
        xy_a2vleP_P21[k1]['src'], xy_a2vleP_P21[k1]['sgn'] = i, -1.0

xy_a2vleP_P21.sort(order='a2')

max_r = MAX_R   # 2.1 (legacy и по умолчанию); --r-max none = inf
rm2 = max_r**2
xy_a2vleP_P21 = xy_a2vleP_P21[numpy.where(xy_a2vleP_P21['a2'][:]<rm2)]

xv_P21  = numpy.zeros((len(xy_a2vleP_P21), 6), dtype='float64')
err_P21 = numpy.zeros(len(xy_a2vleP_P21), dtype='float64')
prob_P21= numpy.zeros(len(xy_a2vleP_P21), dtype='float64')
for i in range(len(xy_a2vleP_P21)):
    xv_P21[i,0] = xy_a2vleP_P21[i]['x']
    xv_P21[i,1] = xy_a2vleP_P21[i]['y_'] * cosbeta
    xv_P21[i,2] = xy_a2vleP_P21[i]['y_'] * sinbeta
    xv_P21[i,3] = 0.0
    xv_P21[i,4] = - xy_a2vleP_P21[i]['vl']*sinbeta 
    xv_P21[i,5] =   xy_a2vleP_P21[i]['vl']*cosbeta 
    err_P21[i]  = xy_a2vleP_P21[i]['err_v']
    prob_P21[i] = xy_a2vleP_P21[i]['prob']

if DATA_SYM == 'legacy':
    n_bin = N_BIN
    tg1 = q_ap*numpy.tan(numpy.pi/8)
    ct2 = q_ap/numpy.tan(numpy.pi/8)
    bound_circR      = [[],[],[],[],[],[],[],[],[]]
    sectors_P21RvleP = [[],[],[],[],[],[],[],[],[]]
    add_vleP         = [[],[],[],[],[],[],[],[],[]]
    sect_i   = [0,0,0,0,0,0,0,0,0]
    app_num_j= [0,0,0,0,0,0,0,0,0]
    max_a2   = [0,0,0,0,0,0,0,0,0]
    sector_star_count = [0,0,0,0,0,0,0,0,0]  # диагностика: сколько звёзд попало в каждый сектор
    sector = 0
    for j in range(len(xy_a2vleP_P21)):
        if(app_num_j[0]>n_bin-1) :
            if(xy_a2vleP_P21['a2'][j] > rm2) :
                break
            if(xy_a2vleP_P21['x'][j] >= 0) :
                if(numpy.abs(xy_a2vleP_P21['y_'][j]) <= tg1*xy_a2vleP_P21['x'][j]) :
                    sector = 1
                else:
                    if(numpy.abs(xy_a2vleP_P21['y_'][j]) < ct2*xy_a2vleP_P21['x'][j]) :
                        if(xy_a2vleP_P21['y_'][j]>0):
                           sector = 2
                        else:
                           sector = 8
                    else:
                        if(xy_a2vleP_P21['y_'][j]>0):
                           sector = 3
                        else:
                           sector = 7
            else:
                if(numpy.abs(xy_a2vleP_P21['y_'][j]) <= tg1*numpy.abs(xy_a2vleP_P21['x'][j])) :
                    sector = 5
                else :
                    if(numpy.abs(xy_a2vleP_P21['y_'][j]) < ct2*numpy.abs(xy_a2vleP_P21['x'][j])) :
                        if(xy_a2vleP_P21['y_'][j]>0):
                            sector = 4
                        else:
                            sector = 6
                    else:
                        if(xy_a2vleP_P21['y_'][j]>0):
                            sector = 3
                        else:
                            sector = 7

            max_a2[sector] = xy_a2vleP_P21['a2'][j]
            sector_star_count[sector] += 1
            if(app_num_j[sector]>n_bin-1) :
                sectors_P21RvleP[sector].extend(numpy.array([add_vleP[sector]]))
                add_vleP[sector] = []
                add_vleP[sector].append(xy_a2vleP_P21[['vl', 'err_v', 'prob']][j])
                sect_i[sector] += 1
                app_num_j[sector] = xy_a2vleP_P21['prob'][j]
                bound_circR[sector].append((xy_a2vleP_P21['a2'][j-1]**0.5 + xy_a2vleP_P21['a2'][j]**0.5)/2)
            else:
                add_vleP[sector].append(xy_a2vleP_P21[['vl', 'err_v', 'prob']][j])
                app_num_j[sector] += xy_a2vleP_P21['prob'][j]
        else:
            add_vleP[0].append(xy_a2vleP_P21[['vl', 'err_v', 'prob']][j])
            app_num_j[0] += xy_a2vleP_P21['prob'][j]
            sector_star_count[0] += 1
            if(app_num_j[0]>n_bin-1) :
                sectors_P21RvleP[0].extend(numpy.array([add_vleP[0]]))
                for s in range(len(bound_circR)):
                    bound_circR[s].append((xy_a2vleP_P21['a2'][j]**0.5 + xy_a2vleP_P21['a2'][j+1]**0.5)/2)

    for s in range(1,len(sectors_P21RvleP)):
        sectors_P21RvleP[s].extend(numpy.array([add_vleP[s]]))
        bound_circR[s].append(max_a2[s]**0.5 + 0.01)

    # --- Guard: вырожденные секторы -----------------------------------------
    # При больших n_bin (или неудачном разбиении) сектор может не получить ни
    # одной звезды за пределами центральной апертуры (max_a2[s] остаётся 0).
    # Тогда bound_circR[s] = [R_центр, 0.01] — внешний радиус МЕНЬШЕ внутреннего,
    # кольцо вырождено (инвертировано), и падение произойдёт много позже в
    # agama.Target с невнятным сообщением. Проверяем монотонность границ и
    # наличие хотя бы одной звезды в каждом секторе явно, здесь и сейчас.
    for s in range(1, len(bound_circR)):
        n_apertures_s = len(bound_circR[s]) - 1
        if sector_star_count[s] == 0 or any(
            bound_circR[s][k+1] <= bound_circR[s][k] for k in range(len(bound_circR[s]) - 1)
        ):
            raise RuntimeError(
                f"Сектор {s}: {sector_star_count[s]} звёзд, {n_apertures_s} апертур "
                f"при n_bin={n_bin} — недостаточно данных для построения апертур этого "
                f"сектора (границы: {bound_circR[s]}). Уменьшите n_bin или проверьте "
                f"разбиение на секторы."
            )

    circ_points = [[],[],[],[],[],[],[],[],[]]
    phit=numpy.linspace(0, 2*numpy.pi, 121)
    circ_points[0] = numpy.column_stack(( numpy.cos(phit) , numpy.sin(phit)*q_ap ))
    for i in (range(1,len(sectors_P21RvleP))) :
        phit = numpy.linspace((i-1.5)*numpy.pi/4, (i-0.5)*numpy.pi/4, 31)
        circ_points[i] = numpy.column_stack(( numpy.cos(phit) , numpy.sin(phit)*q_ap ))

    sectAPP = []
    addAPP = []
    addAPP.append(numpy.vstack((circ_points[0]*bound_circR[0][0])) )
    sectAPP.extend(addAPP)

    for i in range(1,len(bound_circR)) :
        for k in range(len(bound_circR[i])-1) :
            addAPP = []
            addAPP.append(numpy.vstack((circ_points[i]*bound_circR[i][k+1],
                                    list(reversed(circ_points[i]*bound_circR[i][k]) )
                                    )) )
            sectAPP.extend(addAPP)
    APERTURE_POLYGONS, FOLD_V_SIGNS = sectAPP, None   # одна копия каждой апертуры, без свёртки
else:
    _star_uw = numpy.column_stack((xy_a2vleP_P21['x'], xy_a2vleP_P21['y_']))
    if N_BIN is None:
        N_BIN = choose_n_bin(_star_uw, xy_a2vleP_P21['prob'], DATA_SYM, q_ap, max_r, N_APERTURES, RINGS)
    n_bin = N_BIN
    fold_partition = partition_folded(_star_uw, xy_a2vleP_P21['prob'], DATA_SYM, n_bin, q_ap, max_r, RINGS,
                                      N_APERTURES if RINGS == 'quantile' else None)
    bound_circR = [[fold_partition['central']]] + fold_partition['bounds']
    sector_star_count = fold_partition['counts']
    sectAPP = aperture_polygons(fold_partition, DATA_SYM, q_ap)
    APERTURE_POLYGONS, FOLD_V_SIGNS = mirror_polygons(sectAPP, DATA_SYM)
    print(f"[data-sym] {DATA_SYM}: n_bin={n_bin} ({'подобран по N_APERTURES=' + str(N_APERTURES) if N_APERTURES else 'задан'}), "
          f"{len(sectAPP)} апертур x {len(FOLD_V_SIGNS)} зеркальных образов, кольца {RINGS}, "
          f"r_max={max_r:g} ({len(xy_a2vleP_P21)} звёзд), "
          f"звёзд в апертурах (вес): {numpy.round(fold_partition['aperture_weights'], 1).tolist()}")

# ==============================================================
#  КЛАСС WeightedScaler
# ==============================================================
class WeightedScaler:
    STD_FLOOR_FRAC = 0.05

    def __init__(self, mean, std):
        self.mean_ = mean
        self.scale_ = std

    @classmethod
    def std_floor(cls, bounds_original, use_log_scale):
        names = ['Q', 'gh', 'rh', 'rho0']
        lo = numpy.array([bounds_original[n][0] for n in names], dtype=float)
        hi = numpy.array([bounds_original[n][1] for n in names], dtype=float)
        if use_log_scale:
            lo[2:], hi[2:] = numpy.log10(lo[2:]), numpy.log10(hi[2:])
        return cls.STD_FLOOR_FRAC * (hi - lo)
    
    def transform(self, X):
        return (X - self.mean_) / self.scale_
    
    def inverse_transform(self, X):
        return self.mean_ + self.scale_ * X
    
    def fit_transform(self, X):
        return self.transform(X)

def pca_to_params_fixed(pc_coords, model_data, bounds_original):
    scaler = model_data['scaler']
    pca = model_data['pca']
    use_log_scale = model_data['use_log_scale']
    
    pc_coords = numpy.atleast_2d(pc_coords)
    n_input = pc_coords.shape[1]
    n_pca_components = pca.n_components_
    
    if n_input < n_pca_components:
        pc_full = numpy.zeros((pc_coords.shape[0], n_pca_components))
        pc_full[:, :n_input] = pc_coords
    else:
        pc_full = pc_coords[:, :n_pca_components]
    
    X_scaled = pca.inverse_transform(pc_full)
    X_transformed = scaler.inverse_transform(X_scaled)
    
    if use_log_scale:
        X_original = X_transformed.copy()
        X_original[:, 2] = 10**X_transformed[:, 2]
        X_original[:, 3] = 10**X_transformed[:, 3]
    else:
        X_original = X_transformed
    
    param_names = ['Q', 'gh', 'rh', 'rho0']
    result = {}
    
    for i, name in enumerate(param_names):
        val = X_original[0, i]
        lo, hi = bounds_original[name]
        val = numpy.clip(val, lo, hi)
        result[name] = float(val)
    if Q1:
        result['Q'] = 1.0
    
    return result

def params_to_pca_fixed(params_dict, model_data):
    scaler = model_data['scaler']
    pca = model_data['pca']
    use_log_scale = model_data['use_log_scale']
    
    param_names = ['Q', 'gh', 'rh', 'rho0']
    X = numpy.array([[params_dict[name] for name in param_names]])
    if Q1:
        X[0, 0] = 1.0
    
    if use_log_scale:
        X_transformed = X.copy()
        X_transformed[0, 2] = numpy.log10(X[0, 2])
        X_transformed[0, 3] = numpy.log10(X[0, 3])
    else:
        X_transformed = X
    
    X_scaled = scaler.transform(X_transformed)
    pc_coords = pca.transform(X_scaled)
    return pc_coords[0, :pca.n_components_]

# ==============================================================
#  РЕЗЕРВИРОВАНИЕ РАСЧЁТНЫХ ТОЧЕК (превентивная защита от дублей)
# ==============================================================
# Параллельные процессы одной VM делят общий /workspace. Перед дорогой
# оценкой penalty процесс «резервирует» точку в стабильном физическом
# пространстве параметров (Q, gh, rh, rho0) — единственном, общем для всех
# процессов (PCA у каждого своё и дрейфует). Резервация = маленький файл в
# каталоге reservations_i<incl>/. Активность определяется по mtime + TTL:
# если процесс умер во время расчёта, его резервация протухает и точку снова
# можно занять. Дедупликации РЕЗУЛЬТАТОВ не происходит — это только защита
# от одновременного пересчёта одной точки (AGENTS §10: превентивно).
_RESV_PARAM_NAMES = ['Q', 'gh', 'rh', 'rho0']

def reservation_dir(incl):
    d = f"reservations_i{incl:.1f}_{EXP_ID}"
    os.makedirs(d, exist_ok=True)
    return d

def reservation_dist_norm(p1, p2, bounds_original):
    """Евклидово расстояние между точками в нормированном по bounds
    пространстве параметров (каждая ось масштабируется своим диапазоном)."""
    s = 0.0
    for name in _RESV_PARAM_NAMES:
        lo, hi = bounds_original[name]
        rng = (hi - lo) or 1.0
        s += ((p1[name] - p2[name]) / rng) ** 2
    return s ** 0.5

def read_active_reservations(resv_dir, ttl_sec, exclude_suffix=None):
    """Возвращает список активных (не протухших) резерваций других процессов:
    [{'params': {...}, 'suffix': str, 'mtime': float, 'path': str}, ...]."""
    now = time.time()
    out = []
    for fp in glob.glob(os.path.join(resv_dir, '*.resv')):
        try:
            mt = os.path.getmtime(fp)
        except OSError:
            continue
        if now - mt > ttl_sec:
            continue
        try:
            with open(fp) as f:
                parts = f.read().split()
        except OSError:
            continue
        if len(parts) < 5:
            continue
        sfx = parts[4]
        if exclude_suffix is not None and sfx == exclude_suffix:
            continue
        try:
            params = {
                'Q':    float(parts[0]),
                'gh':   float(parts[1]),
                'rh':   float(parts[2]),
                'rho0': float(parts[3]),
            }
        except ValueError:
            continue
        out.append({'params': params, 'suffix': sfx,
                    'mtime': mt, 'path': fp})
    return out

def _claim_file(fp, payload, ttl_sec):
    for _ in range(2):
        try:
            fd = os.open(fp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                stale = time.time() - os.path.getmtime(fp) > ttl_sec
            except FileNotFoundError:
                continue
            if not stale:
                return False
            try:
                os.remove(fp)
                print(f"  [reserve] stale lock reclaimed: {os.path.basename(fp)}")
            except FileNotFoundError:
                pass
            continue
        try:
            os.write(fd, payload.encode())
        finally:
            os.close(fd)
        return True
    return False

def reserve_point(resv_dir, suffix, params, ttl_sec):
    """Атомарно резервирует фиксированный контент-ключ расчётной точки."""
    orblib_name, _ = orblib_key(
        params['Q'], params['gh'], params['rh'], params['rho0'])
    fp = os.path.join(resv_dir, f"{orblib_name}.resv")
    payload = (
        f"{params['Q']:.15g} {params['gh']:.15g} "
        f"{params['rh']:.15g} {params['rho0']:.15g} {suffix}\n"
    )
    if not _claim_file(fp, payload, ttl_sec):
        raise FileExistsError(fp)
    return fp

def release_reservation(fp):
    if not fp:
        return
    try:
        os.remove(fp)
    except OSError:
        pass

def _try_reserve_candidate(params, resv_dir, reserve_eps,
                           reserve_ttl_sec, bounds_original):
    """Превентивное резервирование кандидата в фазе начальных точек.

    Возвращает (resv_fp, skip):
      - skip=True  — точку уже считает другой процесс, кандидат пропускаем;
      - resv_fp    — путь к файлу-резервации (снять через release_reservation)
                     или None, если резервирование выключено (resv_dir is None).

    Резервирует в физическом пространстве (Q, gh, rh, rho0) — том же, что
    использует основной цикл TuRBO (AGENTS §10: превентивно, без дедупа
    результатов).
    """
    if globals().get('orblib_store') is not None:
        check_storage_stop()
        if completed_point(params):
            return None, True
    if resv_dir is None:
        return None, False
    active = read_active_reservations(resv_dir, reserve_ttl_sec,
                                      exclude_suffix=hostname_proc)
    for r in active:
        if reservation_dist_norm(params, r['params'],
                                 bounds_original) < reserve_eps:
            return None, True
    try:
        fp = reserve_point(resv_dir, hostname_proc, params, reserve_ttl_sec)
    except FileExistsError:
        return None, True
    except OSError as e:
        print(f"  [reserve] claim failed: {e}")
        return None, True
    print(f"  [reserve] claimed: {os.path.basename(fp)}")
    return fp, False

class OrblibBusyError(RuntimeError):
    pass

_ORBLIB_BUILD_TTL_SEC = 7200

massSt    = 14.0
# scaleRadius Sersic в AGAMA = R_e, проекционный радиус половинной массы (src/potential_spheroid.h).
# 20.1′ = R_e профиля Wang et al. 2019 (r_s = 16.4′, m = 0.80); прежнее 16.4′ было r_s (DECISIONS 2026-11-22).
scaleRst  =  sc*20.1/60
print(f"Sersic: R_e={SERSIC_RE_ARCMIN}′ = {scaleRst:.6f} kpc, ser_id={SER_ID}")


Upsilon_start = [1.0]
Upsilon_lower = 0.1
Upsilon_upper = 1.6

# ============================================================================
#  ОПТИМИЗАЦИЯ Brent-поиска по Upsilon (включена постоянно).
#  п.1 — адаптивная узкая скобка вокруг предсказанного Upsilon* (медиана недавних
#        найденных значений) + откат к полному диапазону, если минимум на краю.
#  п.3 — субдискретизация орбит во ВНУТРЕННЕМ поиске + один продуктивный full-solve
#        на полной библиотеке в найденной точке: он даёт контрактно-точный penalty
#        и НЕ попадает в историю оптимизации Upsilon (вызывается в обход logger).
#  п.2 — толеранс Brent по Upsilon. Был 1e-3 (избыточно: penalty у минимума плоский,
#        Δpenalty < 1e-3 на последних пробах). 5e-3 даёт ошибку penalty ~0.015
#        (<2% pen_sigma KDE) и срезает 2-3 хвостовые пробы.
#  Обоснование на данных: doc/ai/questions_for_pi.md (Q15).
# ----------------------------------------------------------------------------
UPS_XATOL          = 5e-3   # толеранс Brent по Upsilon (M/L)
UPS_BRACKET_DELTA  = 0.1    # полуширина адаптивной скобки вокруг Upsilon*
UPS_BRACKET_NMED   = 8      # сколько последних Upsilon* усреднять (медиана)
UPS_SUBSAMPLE_FRAC = 0.25   # доля орбит для внутреннего поиска (0 < frac < 1)

#  Скользящая история найденных Upsilon* (используется для предсказания скобки, п.1).
_ups_recent = []

Sersic_m  = 0.80

NumStars  = 1000000
intTime   = 100.
regul     = 1.0
ghorder   = 6
degree    = 2
symmetry  = MODEL_SYMMETRY   # модельные Target ('t'; 'n' при gh_id=2, 'a' при gh_id=4)
usehist   = 0
variant   = 'Hist' if usehist else 'GH'
# RNG policy:
#  - torch (BoTorch acquisition) gets an INDEPENDENT per-process seed, drawn from
#    OS entropy mixed with the process id (hostname_proc) and logged below. This
#    decorrelates the candidate proposals of parallel workers (helps avoid
#    duplicate evaluations — see Goal 0).
#  - the numpy generator is NOT seeded per-process here; the only numpy-random
#    consumer that must be reproducible (the GH-moment error bootstrap below) is
#    explicitly seeded with seed=42 right before it, so the observation-error
#    realization is IDENTICAL in every process (comparable penalties).
#  - NB: neither seed affects AGAMA orbit-IC sampling: densityStars.sample() uses
#    AGAMA's own internal RNG (agama.setRandomSeed, not called) → orbit libraries
#    are identical across processes regardless of these seeds.
_seed_seq    = numpy.random.SeedSequence(entropy=None,
                                         spawn_key=(abs(hash(hostname_proc)) % (2**32),))
process_seed = int(_seed_seq.generate_state(1)[0])
torch.manual_seed(process_seed)
# Per-process RNG for OPTIMIZER SEEDING (initial points only, not physics):
# distinct per process AND per host (process_seed mixes in hostname_proc), so
# parallel workers pick DIFFERENT initial points for a not-yet-explored incl
# instead of recomputing identical ones (Goal 0: avoid duplicate calculations).
proc_rng = numpy.random.default_rng(process_seed)
print(f"[seed] process={hostname_proc} torch seed={process_seed} "
      f"(numpy GH-bootstrap fixed at 42; AGAMA orbit RNG не затронут)")
numpy.set_printoptions(precision=8, linewidth=200, suppress=True)

densityParams = dict(
    type  = 'DensitySphHarm',
    gridr = numpy.linspace(0.0, 2.0, 21),
    lmax  = 4
)

gridv = numpy.linspace(-25, 25, 51)
velpsf = 0.0
hist_degree = 0
hist_gridv  = numpy.linspace(-50, 50, 50)

kinemParams2 = dict(
    type     = 'LOSVD',
    symmetry = symmetry,
    alpha    = alpha,
    beta     = beta,
    gamma    = gamma2 if TARGET_GAMMA == 'posang' else 0.0,   # Q38: zero = апертуры по осям галактики
    psf      = psf2,
    velpsf   = velpsf,
    degree   = degree,
    gridv    = gridv
)

n_grids = 51
n_grids_x_per_bin = n_grids / len(bound_circR[1])
gridx_min = bound_circR[0][0] / n_grids_x_per_bin
n_grids_y_per_bin = n_grids /  len(bound_circR[3])
gridy_min = bound_circR[0][0] * q_ap / n_grids_y_per_bin

# --- Вариант A: сетка строится по ФАКТИЧЕСКИМ апертурам, а не по границам
# секторов 1/3 (bound_circR[1][-1]/bound_circR[3][-1]). Это гарантирует
# покрытие всех апертур сеткой при любом n_bin/double/max_r/симметрии
# (раньше при --no-double диагональные секторы могли выходить за сетку,
# построенную только по секторам 1 и 3 → "datacube does not cover all
# apertures"). Пересобираем gridx/gridy с тем же числом узлов и тем же
# xmin (плотность у центра), но с xmax = максимум |x|/|y| по всем вершинам
# реальных апертур (+ запас gridx_min/gridy_min, как раньше).
_app_pts  = numpy.vstack(APERTURE_POLYGONS)   # legacy: = sectAPP
gridx_max = numpy.abs(_app_pts[:, 0]).max() + gridx_min
gridy_max = numpy.abs(_app_pts[:, 1]).max() + gridy_min
gridx = agama.nonuniformGrid(nnodes=n_grids+1, xmin=gridx_min, xmax=gridx_max)
gridx = numpy.hstack( (list(reversed(-gridx)),gridx[1:]) )
print(gridx)
gridy = agama.nonuniformGrid(nnodes=n_grids+1, xmin=gridy_min, xmax=gridy_max)
gridy = numpy.hstack( (list(reversed(-gridy)),gridy[1:]) )
print(gridy)

# --- Диагностика перед созданием Target: если сетка не покрывает апертуры,
# это должно быть видно из лога СРАЗУ, а не через невнятную ошибку AGAMA.
print("Сводка по секторам перед построением Target:")
print(f"  центральная апертура: {sector_star_count[0]} звёзд, R={bound_circR[0][0]:.4f}")
for s in range(1, len(bound_circR)):
    print(f"  сектор {s}: {sector_star_count[s]} звёзд, "
          f"{len(bound_circR[s]) - 1} апертур, R_outer={bound_circR[s][-1]:.4f}")
print(f"  всего апертур: {len(sectAPP)}, макс. |x|={numpy.abs(_app_pts[:,0]).max():.4f}, "
      f"макс. |y|={numpy.abs(_app_pts[:,1]).max():.4f}")
print(f"  сетка gridx: [{gridx.min():.4f}, {gridx.max():.4f}], узлов={len(gridx)}")
print(f"  сетка gridy: [{gridy.min():.4f}, {gridy.max():.4f}], узлов={len(gridy)}")

# --- Geometry hash: короткий хэш от (gridx, gridy, sectAPP) для orblib_key().
# Любое изменение построения сетки/апертур (n_bin, double, max_r, сам код
# биннинга) даёт другой GEOM_HASH → другое имя файла библиотеки орбит →
# коллизия со старыми несовместимыми шардами исключена ПО ПОСТРОЕНИЮ, а не
# отлавливается постфактум при попытке reuse.
_geom_hasher = hashlib.md5()
if DATA_SYM != 'legacy':
    _geom_hasher.update(f'spatial_psf={psf2!r};'.encode())
_geom_hasher.update(numpy.ascontiguousarray(gridx, dtype='float64').tobytes())
_geom_hasher.update(numpy.ascontiguousarray(gridy, dtype='float64').tobytes())
for _app in APERTURE_POLYGONS:
    _geom_hasher.update(numpy.ascontiguousarray(_app, dtype='float64').tobytes())
GEOM_HASH = _geom_hasher.hexdigest()[:8]
print(f"  GEOM_HASH={GEOM_HASH} (сетка+апертуры; входит в имя файла библиотеки орбит)")

# Target, бинирующий НАБЛЮДЕНИЯ: symmetry задаёт gh_id (DATA_SYMMETRY); модельные
# Target датасетов ниже берут kinemParams2 (MODEL_SYMMETRY).
target       = agama.Target(apertures=APERTURE_POLYGONS, gridx=gridx, gridy=gridy,
                            **dict(kinemParams2, symmetry=DATA_SYMMETRY))
datacube_P21 = fold_losvd(target((xv_P21,prob_P21)), len(sectAPP), FOLD_V_SIGNS).reshape(len(sectAPP), -1)
ghm_moments_P21 = agama.ghMoments(degree=degree, gridv=gridv, matrix=datacube_P21, ghorder=ghorder)

n_boot = 100
bootxv_P21  = numpy.vstack([xv_P21] * n_boot)
# Fixed seed=42: the observation-error realization (Monte-Carlo resampling of the
# measured velocities) must be IDENTICAL in every parallel process, so that the
# resulting GH-moment errors — and hence penalties — are comparable between
# workers. (This is the only numpy-random consumer here; LHS uses its own RNG,
# torch/BoTorch is decorrelated per-process — see RNG policy comment above.)
def bootstrap_velocity_noise(err, src, sgn, n_boot, n_stars, paired):
    """Возмущения скоростей n_boot подряд уложенных копий выборки (seed задаёт вызывающий).
    paired=False (gh_id=0): своё отклонение на каждую строку — дубль независим от оригинала.
    paired=True: одно отклонение на звезду P21 (src), дубль (sgn=-1) получает его со знаком минус,
    т.к. (-X,-Y,-vl) — та же измеренная скорость."""
    if not paired:
        return numpy.hstack([err] * n_boot) * numpy.random.normal(size=n_boot * len(err))
    noise = numpy.random.normal(size=(n_boot, n_stars))
    return (err * sgn * noise[:, src]).reshape(-1)

numpy.random.seed(42)
diffbootVZ  = bootstrap_velocity_noise(err_P21, xy_a2vleP_P21['src'], xy_a2vleP_P21['sgn'],
                                       n_boot, len(P21), PAIRED_BOOT)
bootxv_P21[:,4] += -diffbootVZ*sinbeta
bootxv_P21[:,5] += diffbootVZ*cosbeta
bootcube_P21 = numpy.zeros((len(sectAPP)*n_boot, datacube_P21.shape[1]), dtype='float64')
for i in range(n_boot):
    add_cube = fold_losvd(target((bootxv_P21[i*len(xv_P21):(i+1)*len(xv_P21),:],prob_P21)),
                          len(sectAPP), FOLD_V_SIGNS).reshape(len(sectAPP), -1)
    bootcube_P21[i*len(sectAPP):(i+1)*len(sectAPP),:] = add_cube
    
cube_errors = numpy.std(bootcube_P21.reshape(n_boot, -1), axis=0).reshape(datacube_P21.shape)
ghm_val_P21, ghm_err_P21 = agama.schwarzlib.ghMomentsErrors(degree=degree, gridv=gridv, values=datacube_P21, errors=cube_errors, ghorder=ghorder)
ind = (1,2,6,7,8,9)

print(ghm_val_P21)

datasets = []
densityStars = agama.Density(type='Sersic',sersicIndex=Sersic_m,
                             mass=massSt, scaleRadius=scaleRst, axisRatioZ=axRZst)
datasets.append(agama.schwarzlib.DensityDataset(
    density=densityStars,
    tolerance=0.0,
    **densityParams
) )

class FoldedKinemDatasetGH(agama.schwarzlib.KinemDatasetGH):
    """KinemDatasetGH для --data-sym none/point/bi: ограничения на базовых апертурах sectAPP,
    модельный Target — на всех зеркальных образах; fold_matrix() сворачивает матрицу орбит
    сразу после интегрирования тем же оператором fold_losvd, что и данные."""

    def __init__(self, density, polygons, v_signs, **kwargs):
        super().__init__(density=density, **kwargs)
        base_mass = self.aperture_mass
        self.fold_v_signs = tuple(v_signs)
        self.target_params = dict(self.target_params, apertures=polygons)
        self.target = agama.Target(**self.target_params)
        masses = numpy.asarray(self.target(density)).reshape(len(self.fold_v_signs), self.num_aper)
        self.aperture_mass = masses.sum(axis=0) / density.totalMass()
        self.aperture_mass_err = self.aperture_mass * kwargs.get('tolerance', 0)
        self.ghbasis[:, 0] *= self.aperture_mass / base_mass
        self.response = None
        if VELOCITY_ERRORS == 'mixture':
            kernels, self.kernel_hash = kernels_for(fold_partition, err_P21, prob_P21)
            self.response = VelocityResponse(agama, self, kernels)

    def getOrbitMatrix(self, kinem_matrix, Upsilon):
        if self.response is None:
            return super().getOrbitMatrix(kinem_matrix, Upsilon)
        return self.response.orbit_matrix(self, kinem_matrix, Upsilon)

    def getGHMoments(self, LOSVD=None, Upsilon=None):
        if self.response is None or LOSVD is None:
            return super().getGHMoments(LOSVD, Upsilon)
        return self.response.moments(self, LOSVD, Upsilon)

    def getPenalty(self, model_losvd, Upsilon):
        if self.response is None:
            return super().getPenalty(model_losvd, Upsilon)
        gh = self.getGHMoments(model_losvd, Upsilon)
        mass = model_losvd.reshape(self.num_aper, -1) @ self.response.integrals
        use = self.aperture_mass_err != 0
        return numpy.r_[numpy.sum(((mass-self.aperture_mass)[use]/self.aperture_mass_err[use])**2),
                        numpy.sum(((gh-self.ghm_val)/self.ghm_err)**2, axis=0)]

    def fold_matrix(self, matrix):
        return fold_losvd(matrix, self.num_aper, self.fold_v_signs)


if FOLD_V_SIGNS is None:
    datasets.append(agama.schwarzlib.KinemDatasetGH(
        density   = densityStars,
        tolerance = 0.01,
        ghm_val   = ghm_val_P21[:,ind],
        ghm_err   = ghm_err_P21[:,ind],
        apertures = sectAPP,
        gridx=gridx,
        gridy=gridy,
        **kinemParams2
    ) )
else:
    datasets.append(FoldedKinemDatasetGH(
        density   = densityStars,
        polygons  = APERTURE_POLYGONS,
        v_signs   = FOLD_V_SIGNS,
        tolerance = 0.01,
        ghm_val   = ghm_val_P21[:,ind],
        ghm_err   = ghm_err_P21[:,ind],
        apertures = sectAPP,
        gridx=gridx,
        gridy=gridy,
        **kinemParams2
    ) )

alphah    = 2.0
betah     = 3
# Допустимый диапазон явной alpha в экспериментальном режиме свободной alpha
# (run_local_pca.py --fit-alpha; Hayashi et al. 2020, 2023: 0.5 <= alpha <= 3).
# Научное значение по умолчанию alphah = 2 не меняется.
ALPHA_FIT_BOUNDS = (0.5, 3.0)
# Explicit beta in the diagnostic rh profiles; the default betah stays frozen.
BETA_PROFILE_BOUNDS = (3.0, 10.0)

numOrbits = 100000
# Траектории не запрашиваются у agama.orbit (целевые матрицы накапливает
# RuntimeFncTarget во время интегрирования и от записи траекторий не зависят);
# поле trajsize остаётся в .npz только как обязательный скаляр формата.
TRAJSIZE_STORED = 0
_BASE_EVALUATION_CONTEXT = hashlib.sha256(
    repr((incl, DOUBLE, N_BIN, GH_ID, SER_ID, GEOM_HASH, alphah, betah,
          numOrbits, 100.0, 1.0, 0.1, 1.6,
          UPS_XATOL, UPS_BRACKET_DELTA, UPS_BRACKET_NMED, UPS_SUBSAMPLE_FRAC)).encode()
    + b''.join(numpy.asarray(value).tobytes() for dataset in datasets
               for value in (dataset.cons_val, dataset.cons_err))
).hexdigest()
EVALUATION_CONTEXT = (_BASE_EVALUATION_CONTEXT if (POT_LMAX, POT_NGRID) == (4, 23) else
    hashlib.sha256(
        repr((incl, DOUBLE, N_BIN, GH_ID, SER_ID, GEOM_HASH, alphah, betah,
              numOrbits, 100.0, 1.0, 0.1, 1.6,
              UPS_XATOL, UPS_BRACKET_DELTA, UPS_BRACKET_NMED, UPS_SUBSAMPLE_FRAC,
              POT_LMAX, POT_NGRID)).encode()
        + b''.join(numpy.asarray(value).tobytes() for dataset in datasets
                   for value in (dataset.cons_val, dataset.cons_err))
    ).hexdigest())
if DSYM_TAG:   # model symmetry / Target gamma of the new modes; legacy contexts unchanged
    _BASE_EVALUATION_CONTEXT = hashlib.sha256((_BASE_EVALUATION_CONTEXT + DSYM_TAG).encode()).hexdigest()
    EVALUATION_CONTEXT = hashlib.sha256((EVALUATION_CONTEXT + DSYM_TAG).encode()).hexdigest()
if SCORE_TAG:
    _score = SCORE_TAG + datasets[1].kernel_hash
    _BASE_EVALUATION_CONTEXT = hashlib.sha256((_BASE_EVALUATION_CONTEXT + _score).encode()).hexdigest()
    EVALUATION_CONTEXT = hashlib.sha256((EVALUATION_CONTEXT + _score).encode()).hexdigest()

bounds_original = {
    'Q': (0.05, 2.5),
    'gh': (0.0, 1.6),
    'rh': (0.5, 30.0),
    'rho0': (1.0, 120.0),    # experimental floor (DECISIONS 2026-11-27 Q41: 3; 2026-11-29: 1); production keeps 10
    'Upsilon': (0.1, 1.6)
}

class FunctionLogger:
    def __init__(self, target_func):
        self.target_func = target_func
        self.history = []
    
    def __call__(self, x):
        result = self.target_func(x)
        x_save = numpy.atleast_1d(numpy.asarray(x, dtype=float)).copy()
        self.history.append((x_save, float(result)))
        return result
    
    def clear_history(self):
        self.history.clear()
    
    def save_history(self, filename):
        numpy.save(filename, numpy.array(self.history, dtype=object))

def sync_to_yadisk(local_dir='.', remote_dir='galAgama',
                   timeout=300):
    """
    Синхронизация результатов на Яндекс.Диск через rclone.
    Возвращает True при успехе.
    """
    if globals().get('OFFLINE'):
        print(f"  [offline] выгрузка на Яндекс.Диск пропущена ({remote_dir}): файлы остаются локально")
        return False
    # Список файлов для синхронизации
    if globals().get('orblib_store') is not None and orblib_store.stopped():
        return False
    files_to_sync = [
        UpsFile,
        torchFile_result,
        f"checkpoint_{hostname_proc}.pkl",
        f"diagnose_pca_space_{hostname_proc}.txt"
    ]
    
    success = True
    for filepath in files_to_sync:
        if globals().get('orblib_store') is not None:
            if orblib_store.stopped():
                return False
            timeout = min(timeout, 60)
        if not os.path.exists(filepath):
            print(f"  Пропуск (не найден): {filepath}")
            continue
        
        remote_path = f"{RCLONE_REMOTE}:{remote_dir}/{filepath}"
        cmd = ['rclone', 'copyto', filepath, remote_path,
               '--progress', '--stats-one-line']
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True, text=True,
                timeout=timeout
            )
            if result.returncode == 0:
                size = os.path.getsize(filepath)
                print(f"  ✓ {filepath} → Яндекс.Диск ({size/1024:.1f} KB)")
            else:
                print(f"  ✗ Ошибка {filepath}: {result.stderr[:100]}")
                success = False
        except subprocess.TimeoutExpired:
            print(f"  ✗ Таймаут при загрузке {filepath}")
            success = False
        except FileNotFoundError:
            print("  ✗ rclone не установлен!")
            return False
    
    return success

def load_from_yadisk(storage_patterns, host_patterns,
                     local_dir='.', remote_dir='galAgama',
                     timeout=300, 
                     force_update=False,
                     notify=True):
    """
    Скачивает файлы с Яндекс.Диска по паттернам.
    storage_patterns: паттерны для поиска в хранилище
    host_patterns:    паттерны файлов своего сервера (не скачиваем — они локальные)
    force_update:     True — принудительно перезаписывать локальные файлы
                      (используется при старте скрипта для получения свежих данных)
    """
    
    if globals().get('OFFLINE'):
        print("  [offline] Яндекс.Диск не опрашивается: используются только локальные файлы")
        return
    if globals().get('orblib_store') is not None:
        if orblib_store.stopped():
            return
        timeout = min(timeout, 60)
    # Получаем список файлов в удалённой папке
    try:
        result = subprocess.run(
            ['rclone', 'lsf', f"{RCLONE_REMOTE}:{remote_dir}/"],
            capture_output=True, text=True, timeout=timeout
        )
        if result.returncode != 0:
            msg = f"  [yadisk] Ошибка получения списка: {result.stderr[:100]}"
            print(msg)
            if notify:
                send_notification(msg,
                title=f"Galaxy {hostname_proc}: Файлы не прочитаны с яндекса",
                priority='urgent',
                tags=['warning', 'rotating_light'] )
            return
        remote_files = [f.strip() for f in result.stdout.splitlines()]
    except Exception as e:
        msg = f"  [yadisk] Недоступен: {e}"
        if notify:
            send_notification(msg,
            title=f"Galaxy {hostname_proc}: Файлы не прочитаны с яндекса",
            priority='urgent',
            tags=['warning', 'rotating_light'] )
        print(msg)
        return
    
    # Файлы своего сервера — не перезаписываем НИКОГДА
    own_files = set()
    for pattern in host_patterns:
        for f in glob.glob(pattern):
            own_files.add(os.path.basename(f))
    # Защищаем UpsFile текущего процесса
    own_files.add(os.path.basename(UpsFile))

    if force_update:
        print(f"  [yadisk] force_update=True: "
              f"перезаписываем устаревшие файлы "
           f"(защищены свои: {own_files})")
    
    # Скачиваем файлы по паттернам storage_patterns
    downloaded = 0
    skipped    = 0
    for remote_fname in remote_files:
        if globals().get('orblib_store') is not None and orblib_store.stopped():
            break
        # Проверяем совпадение с паттернами хранилища
        matches_storage = any(
            glob.fnmatch.fnmatch(remote_fname, os.path.basename(p))
            for p in storage_patterns
        )
        if not matches_storage:
            continue
        
        # Свои файлы не перезаписываем никогда
        if remote_fname in own_files:
            skipped += 1
            print(f"  [yadisk] ПРОПУСК (свой файл): {remote_fname}")
            continue

        # Если файл уже есть локально и force_update=False — пропускаем
        local_path = os.path.join(local_dir, remote_fname)
        if os.path.exists(local_path) and not force_update:
            skipped += 1
            continue
        
        # Скачиваем
        remote_path = f"{RCLONE_REMOTE}:{remote_dir}/{remote_fname}"
        cmd = ['rclone', 'copyto', remote_path, remote_fname,
               '--stats-one-line']
        if force_update:
            # Перезаписать даже если время совпадает
            cmd.append('--ignore-times')
        try:
            result = subprocess.run(
                cmd,
                capture_output=True, text=True, timeout=timeout
            )
            if result.returncode == 0:
                size = (os.path.getsize(remote_fname)
                        if os.path.exists(remote_fname) else 0)
                action = "↓↓" if force_update else "↓"
                print(f"  [yadisk] {action} {remote_fname} "
                      f"({size/1024:.1f} KB)")
                downloaded += 1
            else:
                print(f"  [yadisk] ✗ {remote_fname}: "
                      f"{result.stderr[:80]}")
        except Exception as e:
            print(f"  [yadisk] ✗ {remote_fname}: {e}")

    msg = (f"  [yadisk] Скачано/обновлено: {downloaded}, "
           f"пропущено: {skipped}")
    print(msg)
    if notify:
        send_notification(msg,
            title=f"Galaxy {hostname_proc}: Файлы прочитаны с яндекса",
            priority='high',
            tags=['white_check_mark'])

def q1_checkpoint_coords(state, model_data):
    params = state['params_obs']
    if (state.get('q1') != Q1 or state.get('incl') != incl
            or len(params) != len(state['Y_obs'])
            or (Q1 and any(p['Q'] != 1.0 for p in params))):
        raise ValueError('Checkpoint не соответствует режиму Q или текущему incl')
    return numpy.array([params_to_pca_fixed(p, model_data) for p in params])


def save_checkpoint(X_obs, Y_obs, turbo, iteration,
                                sync=True):
    local_file = f"checkpoint_{hostname_proc}.pkl"
    state = {
        'X_obs': X_obs.cpu().numpy(),
        'Y_obs': Y_obs.cpu().numpy(),
        'turbo_length': turbo.length,
        'turbo_success': turbo.success_count,
        'turbo_failure': turbo.failure_count,
        'iteration': iteration,
        'timestamp': datetime.datetime.now().isoformat(),
        'hostname_proc':       hostname_proc,
        # Глобальные счётчики
        'n_h_IC_lw':      number_of_h_IC_lw,
        'n_find_w_U':     number_of_find_w_U,
        'best_target':    best_overall_target,
        'best_Upsilon':   best_overall_Upsilon,
    }
    state.update(phase='turbo', q1=Q1, incl=incl, params_obs=getattr(turbo, 'params_obs', None))
    if state['params_obs'] is None:
        state['params_obs'] = [pca_to_params_fixed(pc, turbo.model_data, turbo.bounds_original)
                               for pc in state['X_obs']]
    if len(state['params_obs']) != len(state['Y_obs']):
        raise ValueError('Checkpoint parameter/target count mismatch')
    if globals().get('orblib_store') is not None:
        state.update(rng_state=proc_rng.bit_generator.state,
                     ups_recent=list(_ups_recent), evaluation_context=EVALUATION_CONTEXT)
   # Локальное сохранение
    tmp_file = local_file + '.tmp'
    with open(tmp_file, 'wb') as f:
        pickle.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_file, local_file)   # атомарная замена
    directory_fd = os.open('.', os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    print(f"  Checkpoint сохранён локально: итерация {iteration}")
    
    # Синхронизация на Яндекс.Диск
    if sync:
        sync_to_yadisk()

# def load_checkpoint(filename='checkpoint.pkl'):
#     if not os.path.exists(filename):
#         return None
#     with open(filename, 'rb') as f:
#         return pickle.load(f)

def finalize(best_params, best_Upsilon, best_penalty):
    """Финальные действия перед выключением."""
    
    print("\n" + "="*50)
    print("ФИНАЛИЗАЦИЯ: сохранение и синхронизация")
    print("="*50)
    
    # 1. Telegram: расчёт завершён
    send_notification(
        f"Расчёт на {hostname_proc} ЗАВЕРШЁН\n"
        f"incl:={incl:.2f}\n"
        f"penalty: {best_penalty:.4f}\n"
        f"Q={best_params['Q']:.4f}, gh={best_params['gh']:.4f}\n"
        f"rh={best_params['rh']:.4f}, rho0={best_params['rho0']:.4f}\n"
        f"Upsilon={best_Upsilon:.4f}",
        title=f"Galaxy {hostname_proc}: Готово",
        priority='high',
        tags=['white_check_mark']
        )
    
    if globals().get('OFFLINE'):
        print(f"\n[offline] Синхронизация пропущена: {UpsFile} и логи остаются локально")
        return

    # 2. Синхронизация
    print("\nСинхронизация на Яндекс.Диск...")
    sync_ok = sync_to_yadisk()
    
    # 3. Telegram: результат синхронизации
    if sync_ok:
        send_notification(f"Файлы {hostname_proc} загружены на Яндекс.Диск \n",
        title=f"Galaxy {hostname_proc}: Готово",
        priority='high',
        tags=['white_check_mark']                      
                          ) #VM выключается...")
    else:
        send_notification(f"Ошибка синхронизации!\nПроверьте файлы  {hostname_proc} на VM перед удалением!",
        title=f"Galaxy {hostname_proc}: Файлы не загружены",
        priority='urgent',
        tags=['warning', 'rotating_light']
       )
    
    # 4. Пауза чтобы убедиться что всё записано
#    print("Ожидание 30 сек для завершения записи...")
#    time.sleep(30)
    
    # 5. Выключение
#    print("Выключение VM...")
#    subprocess.run(['sudo', 'shutdown', '-h', 'now'])

# ==============================================================
#  ЦЕЛЕВАЯ ФУНКЦИЯ
# ==============================================================
def solve_orbit_library(Upsilon, mats, datasets, rhs, pen_cons, pen_reg, mult, details=False):
    matrix = [d.getOrbitMatrix(m, Upsilon).T for d, m in zip(datasets, mats)]
    started = time.perf_counter()
    weights = agama.solveOpt(matrix=matrix, rhs=rhs, rpenq=pen_cons, xpenq=pen_reg) * mult
    seconds = time.perf_counter() - started
    superpositions = [weights.dot(m) for m in mats]
    penalties = [d.getPenalty(s, Upsilon) for d, s in zip(datasets, superpositions)]
    penalty = numpy.sum(penalties[1])
    if not details:
        return penalty, seconds
    return dict(penalty=penalty, seconds=seconds, weights=weights,
                penalties=penalties, superpositions=superpositions,
                residuals=[m.dot(weights) - d.cons_val for m, d in zip(matrix, datasets)])


def halo_IC_lib_weights_pca_fixed(pc_coords, model_data, bounds_original,
                                    densityStars, datasets, alphah, betah,
                                    Upsilon_lower=0.1, Upsilon_upper=1.6,
                                    numOrbits=100000, intTime=100.,
                                    regul=1.,
                                    # НОВЫЙ параметр: прямые параметры без PCA
                                    direct_params=None,
                                    allow_orblib_reuse=True, diagnostic=None):
    global best_overall_Upsilon, best_overall_target, number_of_h_IC_lw, number_of_find_w_U, hostname_proc, UpsFile, _ups_recent, orblib_counter, orblib_archived_rebuilds
    if diagnostic is not None:
        if not callable(diagnostic) or SAVE_ORBLIB or REUSE_ORBLIB or globals().get('orblib_store') is not None:
            raise ValueError('Diagnostic evaluation requires a callback and disabled shared library storage/reuse')
        if direct_params is None or any(
                name not in direct_params or not numpy.isfinite(direct_params[name]) or
                not lo <= direct_params[name] <= hi
                for name, (lo, hi) in bounds_original.items() if name != 'Upsilon'):
            raise ValueError('Diagnostic parameters must be explicit, finite and within bounds')
        if Q1 and direct_params['Q'] != 1.0:
            raise ValueError('Diagnostic parameters conflict with Q1')
    
   # --- РЕЖИМ БЕЗ PCA: direct_params передан напрямую ---
    if direct_params is not None:
        params = direct_params
        if Q1:
            params['Q'] = 1.0
        # Проверка границ
        param_names = ['Q', 'gh', 'rh', 'rho0']
        for name in param_names:
            lo, hi = bounds_original[name]
            params[name] = float(numpy.clip(params[name], lo, hi))
        print(f"  [direct] Q={params['Q']:.4f}, gh={params['gh']:.4f}, "
              f"rh={params['rh']:.4f}, rho0={params['rho0']:.4f}")
        # pc_coords используется только для логирования
#        pc_coords_log = numpy.array([params['Q'], params['gh'],
#                                      params['rh'], params['rho0']])
    else:
        # --- ОБЫЧНЫЙ РЕЖИМ: через PCA ---
        if model_data is None:
            print("  ОШИБКА: model_data=None и direct_params=None. Пропускаем.")
            return -1e6
        
        try:
            params = pca_to_params_fixed(pc_coords, model_data, bounds_original)
            pc_back = params_to_pca_fixed(params, model_data)
            error = numpy.abs(pc_coords - pc_back)
            if error.max() > 0.5:
                print(f"  ВНИМАНИЕ: большая ошибка PCA-преобразования: {error.max():.3f}")
        except Exception as e:
            print(f"  Ошибка при переводе в PCA-координаты: {e}. Пропускаем точку.")
            return -1e6
 
    Q = params['Q']
    gh = params['gh']
    rh = params['rh']
    rho0 = params['rho0']
    alpha_fit = params.get('alpha') if direct_params is not None else None
    if alpha_fit is not None:
        alpha_fit = float(alpha_fit)
        if not (numpy.isfinite(alpha_fit) and ALPHA_FIT_BOUNDS[0] <= alpha_fit <= ALPHA_FIT_BOUNDS[1]):
            raise ValueError(f'explicit alpha={alpha_fit!r} outside {ALPHA_FIT_BOUNDS}')
        if alpha_fit != float(alphah):
            raise ValueError(f'explicit alpha={alpha_fit!r} differs from the alphah argument {alphah!r}')
    beta_fit = params.get('beta') if direct_params is not None else None
    if beta_fit is not None:
        beta_fit = float(beta_fit)
        if not (numpy.isfinite(beta_fit) and BETA_PROFILE_BOUNDS[0] <= beta_fit <= BETA_PROFILE_BOUNDS[1]):
            raise ValueError(f'explicit beta={beta_fit!r} outside {BETA_PROFILE_BOUNDS}')
        if beta_fit != float(betah):
            raise ValueError(f'explicit beta={beta_fit!r} differs from the betah argument {betah!r}')
    halo_shape = {}
    if alpha_fit is not None:
        halo_shape['alpha'] = alpha_fit
    if beta_fit is not None:
        halo_shape['beta'] = beta_fit
    
#    print(f"PCA coords: {pc_coords}")
    print(f"  → Q={Q:.4f}, gh={gh:.4f}, rh={rh:.4f}, rho0={rho0:.4f}"
          + ('' if alpha_fit is None else f", alpha={alpha_fit:.4f}")
          + ('' if beta_fit is None else f", beta={beta_fit:.4f}"))
    _ol_build_fp = None
    _storage_claim = None
    store = globals().get('orblib_store')
    if store is not None:
        store.check_stop()
        if completed_point(params):
            raise OrblibBusyError('completed point')
    
    try:
        densityHalo = agama.Density(
            type='spheroid', 
            alpha=alphah, 
            beta=betah, 
            gamma=gh, 
            axisratioz=Q,
            densitynorm=rho0, 
            scaleradius=rh, 
            outercutoffradius=55.0, 
            cutoffstrength=2.5
        )
        
        _pot_lmax = int(globals().get('POT_LMAX', 4))
        _pot_ngrid = int(globals().get('POT_NGRID', 23))
        if diagnostic is not None or (_pot_lmax, _pot_ngrid) == (4, 23):
            pot_gal = agama.Potential(
                type='Multipole',
                density=agama.Density(densityStars, densityHalo),
                lmax=4, mmax=0, gridSizeR=23
            )
        if diagnostic is not None:
            return diagnostic(baseline=pot_gal, density_stars=densityStars,
                              density_halo=densityHalo, datasets=datasets, params=dict(params),
                              num_orbits=numOrbits, int_time=intTime, regul=regul,
                              upsilon_bounds=(Upsilon_lower, Upsilon_upper),
                              solve_library=solve_orbit_library)
        pot_orbit = (pot_gal if (_pot_lmax, _pot_ngrid) == (4, 23) else
                     agama.Potential(
                         type='Multipole',
                         density=agama.Density(densityStars, densityHalo),
                         lmax=_pot_lmax, mmax=0, gridSizeR=_pot_ngrid
                     ))
        
        # --- Lookup сохранённой библиотеки орбит (--reuse-orblib) ---
        # ТОЛЬКО локальные файлы в ORBLIB_DIR (никакой сети в горячем цикле);
        # синхронизацию с Я.Диском делает оркестратор до/после запуска.
        _ol_name, _ol_path = orblib_key(Q, gh, rh, rho0, **halo_shape)
        _archived = False
        if store is not None:
            try:
                # trajsize НЕ входит в ключ совместимости: он не влияет на
                # matrix_dens/matrix_kinem/ic/inttime, поэтому старая библиотека
                # (trajsize=1000) и новая (0) равно пригодны для переиспользования.
                _expected = dict(Q=Q, gh=gh, rh=rh, rho0=rho0, incl=incl,
                                 double=int(DOUBLE), n_bin=N_BIN, ser_id=SER_ID,
                                 numOrbits=numOrbits, intTime=intTime,
                                 degree=degree, ghorder=ghorder,
                                 gridv_md5=hashlib.md5(gridv.tobytes()).hexdigest(),
                                 gridv_dtype=gridv.dtype.str)
                _expected.update(halo_shape)
                if globals().get('DSYM_TAG'):
                    _expected['dsym_code'] = DSYM_CODE
                if globals().get('SERSIC_RE_ARCMIN') is not None:   # R_e Серсика (ser_id=1)
                    _expected['sersic_re_arcmin'] = SERSIC_RE_ARCMIN
                _archived = store.archived(_ol_name, _expected)
                _bytes = int(1.1 * 8 * numOrbits * (7 + sum(len(d.target) for d in datasets))) + 1048576
                _storage_claim = store.claim(_ol_name, 0 if _archived or os.path.exists(_ol_path) else _bytes)
                if completed_point(params):
                    raise OrblibBusyError('completed point')
            except LibraryBusy:
                raise OrblibBusyError(_ol_name)
            except OrblibBusyError:
                raise
            except Exception as error:
                store.stop(f'Library claim failed: {error}')
                raise StorageStop(error)
        orblib_loaded = False
        if allow_orblib_reuse and REUSE_ORBLIB and os.path.exists(_ol_path):
            _t_load = time.perf_counter()
            try:
                with numpy.load(_ol_path) as _npz:
                    _meta = dict(incl=float(_npz['incl']),
                                 double=int(_npz['double']),
                                 n_bin=int(_npz['n_bin']),
                                 ser_id=int(_npz['ser_id']),
                                 numOrbits=int(_npz['numOrbits']))
                    _meta_exp = dict(incl=float(incl), double=int(DOUBLE),
                                     n_bin=N_BIN, ser_id=SER_ID,
                                     numOrbits=int(numOrbits))
                    for _shape_key, _shape_value in halo_shape.items():
                        _meta[_shape_key] = float(_npz[_shape_key]) if _shape_key in _npz.files else None
                        _meta_exp[_shape_key] = _shape_value
                    # Определение данных/модели (legacy-файлы его не пишут) и время интегрирования.
                    _meta['dsym_code'] = int(_npz['dsym_code']) if 'dsym_code' in _npz.files else None
                    _meta_exp['dsym_code'] = DSYM_CODE if globals().get('DSYM_TAG') else None
                    _meta['intTime'] = float(_npz['intTime']) if 'intTime' in _npz.files else None
                    _meta_exp['intTime'] = float(intTime)
                    _meta['sersic_re_arcmin'] = (float(_npz['sersic_re_arcmin'])
                                                 if 'sersic_re_arcmin' in _npz.files else None)
                    _meta_exp['sersic_re_arcmin'] = globals().get('SERSIC_RE_ARCMIN')
                    if _meta == _meta_exp:
                        matrices = [numpy.asarray(_npz['matrix_dens']),
                                    numpy.asarray(_npz['matrix_kinem'])]
                        ic = numpy.asarray(_npz['ic'])
                        orblib_loaded = True
                    else:
                        print(f"  [orblib] ВНИМАНИЕ: {_ol_name} найден, но метаданные "
                              f"не совпадают: файл={_meta}, ожидается={_meta_exp} — пересчёт")
            except Exception as _e:
                print(f"  [orblib] ВНИМАНИЕ: ошибка чтения {_ol_name}: {_e} — пересчёт")
            if orblib_loaded:
                # Время загрузки учитываем как orbit_time_s (честное сравнение
                # стоимости оценки в логах при reuse vs расчёте).
                sample_time_s = 0.0
                orbit_time_s = time.perf_counter() - _t_load
                print(f"  [orblib] reuse {_ol_name}: load={orbit_time_s:.2f}s "
                      f"dtype={matrices[0].dtype} "
                      f"dens={matrices[0].shape} kinem={matrices[1].shape}")

        if not orblib_loaded:
            if _archived:
                note_archived_rebuild(_ol_name, os.path.exists(_ol_path))
            if SAVE_ORBLIB:
                _ol_build_fp = f"{_ol_path}.building"
                _build_payload = f"{hostname_proc} {time.time():.6f}\n"
                if not _claim_file(_ol_build_fp, _build_payload,
                                   _ORBLIB_BUILD_TTL_SEC):
                    raise OrblibBusyError(_ol_name)
                print(f"  [orblib] build claimed: {_ol_name}")
            _t_sample = time.perf_counter()
            ic = numpy.vstack((
                densityStars.sample(int(numOrbits), potential=pot_orbit)[0]
            ))
            sample_time_s = time.perf_counter() - _t_sample

            _t_orbit = time.perf_counter()
            inttime = pot_orbit.Tcirc(ic) * intTime
            log_mem('before integration')
            # Траектории НЕ запрашиваются: при trajsize=1000 agama.orbit
            # выделял ~3.2 GB на процесс (100000 × (1000×6 float32 + 1000
            # float64)), и этот массив выбрасывался следующей же строкой.
            with agama.setNumThreads(AGAMA_ORBIT_THREADS):
                matrices = agama.orbit(
                    potential=pot_orbit,
                    ic=ic,
                    time=inttime,
                    Omega=0.0,
                    targets=[d.target for d in datasets]
                )
            orbit_time_s = time.perf_counter() - _t_orbit
            if len(matrices) != len(datasets):
                raise RuntimeError(f'agama.orbit вернул {len(matrices)} матриц '
                                   f'при {len(datasets)} датасетах')
            # --data-sym none/point/bi: свернуть LOSVD зеркальных образов на базовые апертуры
            matrices = [d.fold_matrix(m) if hasattr(d, 'fold_matrix') else m
                        for d, m in zip(datasets, matrices)]
            log_mem('after integration')
            print(f"  [orbitlib] sample={sample_time_s:.1f}s orbit={orbit_time_s:.1f}s "
                  f"(numOrbits={numOrbits}, intTime={intTime}, omp_threads={AGAMA_ORBIT_THREADS}, "
                  f"траектории не записываются)")

        # --- Сохранение библиотеки орбит (matrices + ic) ---
        # Имя КОНТЕНТ-АДРЕСНОЕ по физике модели: (incl, удвоение, n_bin,
        # ser_id) + хэш параметров ГАЛО (Q, gh, rh, rho0). НЕ включает:
        #   * gh_id  — проекционные матрицы не зависят от GH-коэффициентов
        #              наблюдений (те меняют лишь cons_val/cons_err датасета) →
        #              библиотека переиспользуема для gh_id=0 и 1 (gh_id=2 меняет
        #              модельные Target: маркер msym в orblib_key, сохранение запрещено);
        #   * hostname — чтобы библиотеки разных процессов объединялись (union),
        #              а точки-дубликаты дедуплицировались.
        # Орбитные IC стохастичны (RNG AGAMA) → для одних параметров содержимое
        # у разных процессов различается; берём первую готовую (skip-if-exists),
        # одной реализации достаточно. Запись атомарная (tmp + os.replace).
        # Ключ строится в orblib_key() — общая точка для save и lookup.
        # Матрицы хранятся в float64 (не float32) — для bit-воспроизводимости
        # penalty при reuse; цена — ~2x размер файла (логируется ниже).
        orblib_save_info = None
        if SAVE_ORBLIB and not orblib_loaded and not _archived:
            orblib_counter += 1
            if os.path.exists(_ol_path):
                _ol_mb = os.path.getsize(_ol_path) / 1e6
                orblib_save_info = (_ol_name, _ol_mb, 0.0)
                print(f"  [orblib] уже есть {_ol_name} ({_ol_mb:.1f} MB) — сохранение пропущено")
            else:
                _t_ol  = time.perf_counter()
                _ol_tmp = f"{_ol_path}.{os.getpid()}.tmp"
                try:
                    _mats = dict(matrix_dens=matrices[0], matrix_kinem=matrices[1])
                    _raw64_mb = 8 * sum(numpy.asarray(a).size for a in
                                        (*_mats.values(), ic, inttime)) / 1e6
                    # save_slot ограничивает число одновременных писателей на
                    # VM (ORBLIB_SAVE_SLOTS): конвертация + deflate + hashing у
                    # всех процессов разом и вызвали зависание 2026-09-29.
                    with (store.save_slot() if store is not None
                          else contextlib.nullcontext()):
                        log_mem(f'before npz write {_ol_name}')
                        # Файл-объект → numpy НЕ добавляет .npz к имени (детерминировано)
                        for _save_attempt in range(2 if store is not None else 1):
                            try:
                                with open(_ol_tmp, 'wb') as _fh:
                                    # size+MD5 считаются в том же проходе, что и запись,
                                    # поэтому register() не перечитывает файл дважды.
                                    _hashed = HashingWriter(_fh)
                                    write_orblib_npz(
                                        _hashed, _mats, ic, inttime,
                                        dict(Q=Q, gh=gh, rh=rh, rho0=rho0, incl=incl,
                                             numOrbits=numOrbits, trajsize=TRAJSIZE_STORED,
                                             intTime=intTime, gridv=gridv,
                                             degree=degree, ghorder=ghorder,
                                             n_bin=N_BIN, double=int(DOUBLE), ser_id=SER_ID,
                                             **({'dsym_code': DSYM_CODE} if globals().get('DSYM_TAG') else {}),
                                             **({'sersic_re_arcmin': SERSIC_RE_ARCMIN}
                                                if globals().get('SERSIC_RE_ARCMIN') is not None else {}),
                                             **halo_shape))
                                    _fh.flush()
                                    os.fsync(_fh.fileno())
                                break
                            except OSError:
                                if store is None or _save_attempt:
                                    raise
                                time.sleep(1)
                        log_mem(f'after npz write {_ol_name}')
                        os.replace(_ol_tmp, _ol_path)   # атомарная публикация
                        if store is not None:
                            store.register(_ol_name, size=_hashed.size,
                                           md5=_hashed.checksum.hexdigest())
                        log_mem(f'after register {_ol_name}')
                    _ol_dt = time.perf_counter() - _t_ol
                    _ol_mb = os.path.getsize(_ol_path) / 1e6
                    orblib_save_info = (_ol_name, _ol_mb, _ol_dt)
                    print(f"  [orblib] saved {_ol_name} ({_ol_mb:.1f} MB, {_ol_dt:.1f}s, "
                          f"dens={numpy.shape(matrices[0])} kinem={numpy.shape(matrices[1])})")
                    print(f"  [orblib] float64: raw={_raw64_mb:.1f} MB "
                          f"(блочная конвертация, без полной копии в памяти), "
                          f"после сжатия {_ol_mb:.1f} MB")
                except Exception as _e:
                    print(f"  [orblib] ОШИБКА сохранения {_ol_name}: {_e}")
                    if store is not None:
                        store.stop(f'Library save failed: {_ol_name}: {_e}')
                        raise StorageStop(_e)
                    if os.path.exists(_ol_tmp):
                        try:
                            os.remove(_ol_tmp)
                        except OSError:
                            pass

    except OrblibBusyError:
        raise
    except Exception as e:
        if diagnostic is not None:
            raise
        print(f"  Ошибка при создании модели: {e}")
        return -1e6
    finally:
        release_reservation(_ol_build_fp)
        if store is not None and _storage_claim is not None:
            store.release(_storage_claim, _ol_name)
    
    num_dof = sum([sum(d.cons_err > 0) for d in datasets])
    mult = num_dof**0.5 * 10
    rhs = [d.cons_val / mult for d in datasets]
    pen_cons = [2 * d.cons_err**-2 for d in datasets]
    totalMass = 1.0
    pen_reg = 2. * regul * numpy.ones(numOrbits) * numOrbits / totalMass**2
    
    # Времена solveOpt по каждой пробе Upsilon. Копятся в памяти и пишутся
    # на диск ОДИН раз после минимизации (как и история Upsilon), чтобы не
    # дёргать диск на каждой итерации solveOpt.
    solveopt_times = []
    
    def _eval_penalty(Upsilon, mats, pen_reg_loc, record=True):
        global number_of_find_w_U
        _ups_val = float(numpy.ravel(numpy.asarray(Upsilon))[0])
        try:
            pen, solve_seconds = solve_orbit_library(
                Upsilon, mats, datasets, rhs, pen_cons, pen_reg_loc, mult)
            if record:
                solveopt_times.append((_ups_val, solve_seconds))
            number_of_find_w_U += 1
            return pen
        except Exception as e:
            if record:
                solveopt_times.append((_ups_val, float('nan')))
            msg = f"Error with parameters: {params}, Upsilon: {Upsilon},\n Error: {e}"
            print(msg)
            with open(UpsFile, 'a') as f:
                f.write("#" + msg)
            return 1e6

    # --- п.3: субдискретизация орбит для ВНУТРЕННЕГО поиска ---
    if 0.0 < UPS_SUBSAMPLE_FRAC < 1.0:
        n_sub = min(numOrbits, max(1000, int(numOrbits * UPS_SUBSAMPLE_FRAC)))
        sub_idx = proc_rng.choice(numOrbits, size=n_sub, replace=False)
        mats_search    = [m[sub_idx] for m in matrices]
        pen_reg_search = 2. * regul * numpy.ones(n_sub) * n_sub / totalMass**2
        print(f"  [subsample] внутренний поиск на {n_sub}/{numOrbits} орбитах")
    else:
        mats_search, pen_reg_search = matrices, pen_reg

    def find_weights_Ups(Upsilon):
        return _eval_penalty(Upsilon, mats_search, pen_reg_search, record=True)

    logger = FunctionLogger(find_weights_Ups)

    # --- п.1: адаптивная узкая скобка вокруг предсказанного Upsilon* ---
    if len(_ups_recent) > 0:
        ups0 = float(numpy.median(_ups_recent[-UPS_BRACKET_NMED:]))
        lo = max(Upsilon_lower, ups0 - UPS_BRACKET_DELTA)
        hi = min(Upsilon_upper, ups0 + UPS_BRACKET_DELTA)
        print(f"  [adaptive] скобка [{lo:.3f}, {hi:.3f}] вокруг Ups0={ups0:.3f}")
    else:
        lo, hi = Upsilon_lower, Upsilon_upper

    min_penalty_Ups = minimize_scalar(
        logger,
        bounds=(lo, hi),
        method='bounded',
        options={'xatol': UPS_XATOL, 'maxiter': 50}
    )
    # Откат к полному диапазону, если минимум упёрся в край узкой скобки.
    if (lo > Upsilon_lower or hi < Upsilon_upper) and \
            (min_penalty_Ups.x <= lo + 1e-6 or min_penalty_Ups.x >= hi - 1e-6):
        print("  [adaptive] минимум на краю узкой скобки → повтор на полном диапазоне")
        min_penalty_Ups = minimize_scalar(
            logger,
            bounds=(Upsilon_lower, Upsilon_upper),
            method='bounded',
            options={'xatol': UPS_XATOL, 'maxiter': 50}
        )

    min_Ups = float(min_penalty_Ups.x)

    # --- п.3: финальный ПРОДУКТИВНЫЙ solve на полной библиотеке орбит в найденной
    #     точке. Даёт контрактно-точный penalty (полные numOrbits). Вызывается
    #     напрямую, в обход logger → НЕ попадает в историю оптимизации Upsilon. ---
    if mats_search is not matrices:
        min_pen = float(_eval_penalty(min_Ups, matrices, pen_reg, record=True))
        print(f"  [subsample] финальный продуктивный full-solve: penalty={min_pen:.6f}")
    else:
        min_pen = float(min_penalty_Ups.fun)

    # Обновляем скользящую историю Upsilon* (для предсказания скобки, п.1).
    if numpy.isfinite(min_Ups):
        _ups_recent.append(min_Ups)
        if len(_ups_recent) > 64:
            del _ups_recent[0]
    
    number_of_h_IC_lw += 1
    log_mem('after Upsilon search')
    print("number_of_h_IC_lw = ",number_of_h_IC_lw, "N_U = ", number_of_find_w_U)
    print(f"  → min_penalty={min_pen:.6f}, Upsilon={min_Ups:.4f}")
    
    if -min_pen > best_overall_target:
        best_overall_target = -min_pen
        best_overall_Upsilon = min_Ups
    
    with open(UpsFile, 'a') as f:
        if store is not None:
            f.write(f'# storage-context {EVALUATION_CONTEXT}\n')
        f.write(f"# Server: {hostname_proc}\n")
        f.write(f"{incl:0.3f} {Q:0.15f} {gh:0.15f} {rh:0.15f} {rho0:0.15f} "
                f"{min_Ups:0.15f} {min_pen:0.15f} {datetime.datetime.now()}\n")
        if alpha_fit is not None:
            f.write(f"# halo alpha: alpha={alpha_fit!r}\n")
        if beta_fit is not None:
            f.write(f"# halo beta: beta={beta_fit!r}\n")
        pc_str = " ".join([f"{x:.6f}" for x in numpy.atleast_1d(pc_coords)])
        f.write(f"# PCA: {pc_str}\n")
        f.write("# Optimization history (Upsilon values -> function values):\n")
        for i, (upsilon, func_val) in enumerate(logger.history):
            if numpy.ndim(upsilon) == 0:
                upsilon_str = f"{float(upsilon):.15f}"
            else:
                upsilon_str = " ".join([f"{x:.15f}" for x in numpy.atleast_1d(upsilon)])
            f.write(f"# {i:4d}: [{upsilon_str}] -> {func_val:.15f}\n")
        # --- Времена solveOpt (батч-запись, всё в комментариях) ---
        f.write("# solveOpt times (s) per Upsilon probe:\n")
        for i, (ups_val, dt) in enumerate(solveopt_times):
            f.write(f"# T {i:4d}: Upsilon={ups_val:.15f} solveOpt_s={dt:.6f}\n")
        _valid = numpy.array([dt for _, dt in solveopt_times if dt == dt])
        if _valid.size:
            f.write(f"# solveOpt summary: n={_valid.size} "
                    f"total_s={_valid.sum():.6f} mean_s={_valid.mean():.6f} "
                    f"median_s={numpy.median(_valid):.6f} "
                    f"min_s={_valid.min():.6f} max_s={_valid.max():.6f}\n")
        # --- Времена построения библиотеки орбит (доминирующая стоимость оценки) ---
        f.write(f"# orbitlib times (s): sample_s={sample_time_s:.6f} "
                f"orbit_s={orbit_time_s:.6f} "
                f"total_s={sample_time_s + orbit_time_s:.6f} "
                f"(numOrbits={numOrbits} trajsize_stored={TRAJSIZE_STORED} "
                f"intTime={intTime} omp_threads={AGAMA_ORBIT_THREADS})\n")
        if orblib_save_info is not None:
            f.write(f"# orblib saved: {orblib_save_info[0]} "
                    f"size_MB={orblib_save_info[1]:.3f} "
                    f"save_s={orblib_save_info[2]:.3f}\n")
        elif orblib_loaded:
            f.write(f"# orblib reused: {_ol_name} load_s={orbit_time_s:.3f}\n")
        elif _archived:
            f.write(f"# orblib archive-first-wins: {_ol_name}; current evaluation rebuilt "
                    f"archived_rebuilds={orblib_archived_rebuilds}\n")
        f.write("# End of history\n\n")
        if store is not None:
            f.flush()
            os.fsync(f.fileno())
    
    print("4UpsBoTorch writed")
    logger.clear_history()
    print("logger history cleaned")
    if store is not None and checkpoint_for_stop is save_initial_checkpoint:
        save_initial_checkpoint()
        store.check_stop()
    return -min_pen


# ==============================================================
#  ПОИСК БЛИЖАЙШЕГО НАКЛОНЕНИЯ И BOOTSTRAP НАЧАЛЬНЫХ ТОЧЕК
# ==============================================================

def find_nearest_incl_data(storage_patterns, host_patterns,
                            target_incl, min_points=10,
                            timeout=300):
    """
    Ищет в файлах результатов данные для наклонения,
    ближайшего к target_incl.
    
    Возвращает:
        data_nearest : numpy.ndarray shape (N, 7) или None
                       [incl, Q, gh, rh, rho0, Upsilon, penalty]
        nearest_incl : float — найденное ближайшее наклонение
        dist         : float — расстояние |target_incl - nearest_incl|
    """
    # --- Скачиваем свежие файлы ---
    load_from_yadisk(storage_patterns, host_patterns, timeout=timeout, force_update=True)

    # --- Собираем список файлов ---
    all_files = []
    for pattern in host_patterns + storage_patterns:
        for f in glob.glob(pattern):
            if f not in all_files:
                all_files.append(f)

    if not all_files:
        print("  [find_nearest_incl] Нет файлов для анализа")
        return None, None, float('inf')

    # --- Читаем все строки, собираем уникальные incl ---
    all_rows = []
    for filepath in all_files:
        try:
            with open(filepath, 'r') as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split()
                    if len(parts) < 7:
                        continue
                    try:
                        row = [float(p) for p in parts[:7]]
                        # Базовые проверки
                        if row[3] <= 0 or row[4] <= 0:
                            continue
                        if row[6] >= 1e5:
                            continue
                        if Q1 and row[1] != 1.0:
                            continue
                        all_rows.append(row)
                    except ValueError:
                        continue
        except FileNotFoundError:
            pass

    if not all_rows:
        print("  [find_nearest_incl] Файлы пусты или нечитаемы")
        return None, None, float('inf')

    data_all = numpy.array(all_rows)

    # --- Уникальные наклонения (исключая target_incl) ---
    unique_incls = numpy.unique(numpy.round(data_all[:, 0], 2))
    # Убираем само целевое наклонение
    unique_incls = unique_incls[numpy.abs(unique_incls - target_incl) > 0.01]

    if len(unique_incls) == 0:
        print("  [find_nearest_incl] Нет других наклонений в файлах")
        return None, None, float('inf')

    print(f"  [find_nearest_incl] Найдены наклонения: {unique_incls}")

    # --- Ищем ближайшее с достаточным числом точек ---
    dists = numpy.abs(unique_incls - target_incl)
    order = numpy.argsort(dists)

    for idx in order:
        candidate_incl = unique_incls[idx]
        mask = numpy.abs(data_all[:, 0] - candidate_incl) < 0.01
        candidate_data = data_all[mask]

        if len(candidate_data) >= min_points:
            dist = float(dists[idx])
            print(f"  [find_nearest_incl] Выбрано incl={candidate_incl:.2f} "
                  f"(dist={dist:.2f}°, {len(candidate_data)} точек)")
            return candidate_data, float(candidate_incl), dist

    # Если ни одно не прошло порог min_points — берём ближайшее
    best_idx       = order[0]
    nearest_incl   = float(unique_incls[best_idx])
    dist           = float(dists[best_idx])
    mask           = numpy.abs(data_all[:, 0] - nearest_incl) < 0.01
    nearest_data   = data_all[mask]
    print(f"  [find_nearest_incl] Ближайшее (мало точек): "
          f"incl={nearest_incl:.2f} (dist={dist:.2f}°, "
          f"{len(nearest_data)} точек)")
    return nearest_data, nearest_incl, dist


def select_bootstrap_candidates(data_nearest, n_bootstrap,
                                 penalty_cutoff_frac=0.5,
                                 strategy='best_diverse',
                                 rng=None):
    """
    Выбирает n_bootstrap кандидатов из data_nearest для пересчёта.
    
    Стратегии:
      'best'        — просто лучшие по penalty
      'best_diverse'— лучшие + равномерное покрытие пространства параметров
      'uniform'     — равномерное покрытие без учёта penalty
    
    Возвращает: список словарей {'Q', 'gh', 'rh', 'rho0'}
    """
    # Сортируем по penalty
    data_sorted = data_nearest[numpy.argsort(data_nearest[:, 6])]

    # Отсечка: берём только лучшие penalty_cutoff_frac
    n_pool = max(n_bootstrap, int(len(data_sorted) * penalty_cutoff_frac))
    n_pool = min(n_pool, len(data_sorted))
    pool   = data_sorted[:n_pool]

    if rng is not None and len(pool) > n_bootstrap:
        # Per-process decorrelation (Goal 0): each parallel worker draws a
        # DIFFERENT subset from the good pool (weighted toward lower penalty),
        # so processes don't recompute identical initial points. Falls back to
        # the deterministic strategies below when rng is None or the pool is
        # too small to differentiate workers.
        ranks    = numpy.arange(len(pool))
        weights  = numpy.exp(-ranks / max(1.0, len(pool) / 3.0))
        weights /= weights.sum()
        sel_idx  = numpy.sort(rng.choice(len(pool), size=n_bootstrap,
                                         replace=False, p=weights))
        selected = pool[sel_idx]

    elif strategy == 'best':
        selected = pool[:n_bootstrap]

    elif strategy == 'best_diverse':
        # Берём половину лучших, половину — равномерно из пула
        n_best = max(1, n_bootstrap // 2)
        n_div  = n_bootstrap - n_best
        best_part = pool[:n_best]

        # Равномерное покрытие: делим пул на n_div частей
        if n_div > 0 and len(pool) > n_best:
            rest    = pool[n_best:]
            indices = numpy.linspace(0, len(rest) - 1,
                                     n_div, dtype=int)
            div_part = rest[indices]
            selected = numpy.vstack([best_part, div_part])
        else:
            selected = best_part

    elif strategy == 'uniform':
        indices  = numpy.linspace(0, len(pool) - 1,
                                  n_bootstrap, dtype=int)
        selected = pool[indices]

    else:
        raise ValueError(f"Неизвестная стратегия: {strategy}")

    # Преобразуем в список словарей
    candidates = []
    for row in selected:
        candidates.append({
            'Q':    1.0 if Q1 else float(row[1]),
            'gh':   float(row[2]),
            'rh':   float(row[3]),
            'rho0': float(row[4]),
        })

    return candidates


def _periodic_bootstrap_sync(n_done, sync_interval, target_incl,
                             storage_patterns, host_patterns,
                             min_total_points):
    """Минимальный вариант: во время фазы начальных точек периодически
    (каждые sync_interval точек) выгружает свои результаты на Яндекс.Диск
    и проверяет, не набралось ли уже достаточно точек (свои +
    параллельные) для построения PCA.

    Возвращает свежий снимок данных (numpy array, 7 столбцов) если порог
    min_total_points достигнут — сигнал к раннему выходу; иначе None.
    """
    if not sync_interval or n_done == 0 or n_done % sync_interval != 0:
        return None
    print(f"  [bootstrap-sync] выгрузка своих результатов и проверка "
          f"параллельных (после {n_done} точек)...")
    sync_to_yadisk()   # только печать, без ntfy
    if (min_total_points is None or storage_patterns is None
            or host_patterns is None):
        return None
    data_now, _ = load_fresh_data_from_files(
        storage_patterns = storage_patterns,
        host_patterns    = host_patterns,
        incl_filter      = target_incl,
        use_log_scale    = False,
        exclude_suffix   = None,     # считаем все точки на incl
        return_full      = True,
        notify           = False,    # тихая сверка
    )
    n_total = len(data_now) if data_now is not None else 0
    print(f"  [bootstrap-sync] всего точек на incl={target_incl:.2f}°: "
          f"{n_total} (порог {min_total_points})")
    if n_total >= min_total_points:
        print("  [bootstrap-sync] достаточно данных — ранний выход.")
        return data_now
    return None


def bootstrap_initial_points_from_nearest_incl(
        storage_patterns,
        host_patterns,
        target_incl,
        model_data_template,
        bounds_original,
        n_bootstrap=8,
        penalty_cutoff_frac=0.5,
        strategy='best_diverse',
        max_dist_warn=20.0,
        rng=None,
        sync_interval=None,
        min_total_points=None,
        resv_dir=None,
        reserve_eps=0.02,
        reserve_ttl_sec=7200,
):
    """
    Формирует начальные точки для нового target_incl,
    пересчитывая penalty для лучших параметров из ближайшего наклонения.
    
    Параметры:
        storage_patterns     : паттерны файлов хранилища
        host_patterns        : паттерны файлов своего сервера
        target_incl          : целевое наклонение (градусы)
        model_data_template  : PCA-модель (для обратного преобразования)
                               Если None — используются сырые параметры
        bounds_original      : словарь границ параметров
        n_bootstrap          : сколько точек пересчитать
        penalty_cutoff_frac  : доля лучших точек для пула кандидатов
        strategy             : стратегия выбора ('best', 'best_diverse',
                               'uniform')
        max_dist_warn        : предупреждение если расстояние > этого (°)
    
    Возвращает:
        bootstrap_results : list of dict
            [{'params': {...}, 'penalty': float, 'Upsilon': float}, ...]
        nearest_incl      : float
        dist              : float
    """
    print("\n" + "=" * 60)
    print(f"BOOTSTRAP: начальные точки для incl={target_incl:.2f}°")
    print("=" * 60)

    # --- Шаг 1: найти ближайшее наклонение ---
    data_nearest, nearest_incl, dist = find_nearest_incl_data(
        storage_patterns = storage_patterns,
        host_patterns    = host_patterns,
        target_incl      = target_incl,
    )

    if data_nearest is None:
        print("  [bootstrap] Нет данных для bootstrap. "
              "Будут использованы случайные точки.")
        return [], None, float('inf'), None

    if dist > max_dist_warn:
        msg = (f"  [bootstrap] ВНИМАНИЕ: ближайшее наклонение "
               f"incl={nearest_incl:.2f}° далеко от целевого "
               f"incl={target_incl:.2f}° (dist={dist:.1f}°). "
               f"Начальные точки могут быть неточными.")
        print(msg)
        send_notification(
            msg,
            title=f"Galaxy {hostname_proc}: Bootstrap предупреждение",
            priority='low',
            tags=['warning']
        )

    print(f"  Ближайшее наклонение: incl={nearest_incl:.2f}° "
          f"(расстояние {dist:.2f}°)")
    print(f"  Доступно точек: {len(data_nearest)}")
    print(f"  Стратегия выбора: {strategy}, n_bootstrap={n_bootstrap}")

    # --- Шаг 2: выбрать кандидатов ---
    candidates = select_bootstrap_candidates(
        data_nearest,
        n_bootstrap          = n_bootstrap,
        penalty_cutoff_frac  = penalty_cutoff_frac,
        strategy             = strategy,
        rng                  = rng,
    )

    print(f"\n  Выбрано кандидатов: {len(candidates)}")
    print(f"  {'#':>3s}  {'Q':>8s}  {'gh':>8s}  "
          f"{'rh':>8s}  {'rho0':>8s}")
    print(f"  {'-'*45}")
    for i, c in enumerate(candidates):
        print(f"  {i+1:3d}  {c['Q']:8.4f}  {c['gh']:8.4f}  "
              f"{c['rh']:8.4f}  {c['rho0']:8.4f}")

    # --- Шаг 3: пересчёт penalty для target_incl ---
    bootstrap_results = []
    n_success = 0
    n_failed  = 0

    print(f"\n  Пересчёт penalty для incl={target_incl:.2f}°...")

    data_refresh = None   # свежий снимок диска при раннем выходе
    for i, params in enumerate(candidates):
        print(f"\n  [{i+1}/{len(candidates)}] "
              f"Q={params['Q']:.4f}, gh={params['gh']:.4f}, "
              f"rh={params['rh']:.4f}, rho0={params['rho0']:.4f}")

        # --- Превентивное резервирование кандидата ---
        resv_fp, skip = _try_reserve_candidate(
            params, resv_dir, reserve_eps, reserve_ttl_sec, bounds_original)
        if skip:
            print("    [reserve] пропуск: точку считает другой процесс")
            data_refresh = _periodic_bootstrap_sync(
                i + 1, sync_interval, target_incl,
                storage_patterns, host_patterns, min_total_points)
            if data_refresh is not None:
                break
            continue

        # Переводим в PCA-координаты (если модель есть)
        if model_data_template is not None:
            try:
                pc_coords = params_to_pca_fixed(params, model_data_template)
            except Exception as e:
                print(f"    Ошибка params_to_pca: {e}, "
                      f"используем прямые параметры")
                # Создаём фиктивные PCA-координаты
                pc_coords = _params_to_dummy_pc(
                    params, model_data_template, bounds_original
                )
        else:
            # Без PCA-модели: создаём dummy-координаты
            pc_coords = _params_to_dummy_pc(
                params, None, bounds_original
            )

        # Вычисляем penalty для нового incl
        # (глобальные переменные densityStars, datasets, alphah, betah
        #  уже обновлены для target_incl при старте скрипта)
        try:
            y_val = halo_IC_lib_weights_pca_fixed(
                pc_coords,
                model_data_template,
                bounds_original,
                densityStars, datasets, alphah, betah,
                # НОВОЕ: передаём прямые параметры если модели нет
                direct_params=(params if model_data_template is None else None)
            )
            penalty = -y_val

            if numpy.isfinite(penalty) and penalty < 1e5:
                bootstrap_results.append({
                    'params':  params,
                    'penalty': penalty,
                    'pc':      pc_coords,
                })
                n_success += 1
                print(f"    ✓ penalty={penalty:.6f}")
            else:
                print(f"    ✗ penalty={penalty:.6f} (невалидное значение)")
                n_failed += 1

        except OrblibBusyError:
            print("    [orblib] build busy → следующий bootstrap-кандидат")
        except Exception as e:
            print(f"    ✗ Ошибка вычисления: {e}")
            n_failed += 1
        finally:
            release_reservation(resv_fp)

        data_refresh = _periodic_bootstrap_sync(
            i + 1, sync_interval, target_incl,
            storage_patterns, host_patterns, min_total_points)
        if data_refresh is not None:
            break

    # --- Итог ---
    print(f"\n  Bootstrap завершён: "
          f"успешно={n_success}, ошибок={n_failed}")

    if bootstrap_results:
        best_pen = min(r['penalty'] for r in bootstrap_results)
        print(f"  Лучший penalty из bootstrap: {best_pen:.6f}")

        send_notification(
            f"Bootstrap для incl={target_incl:.2f}° завершён\n"
            f"Ближайшее incl={nearest_incl:.2f}° (dist={dist:.1f}°)\n"
            f"Успешно: {n_success}/{len(candidates)}\n"
            f"Лучший penalty: {best_pen:.6f}",
            title=f"Galaxy {hostname_proc}: Bootstrap",
            priority='default',
            tags=['white_check_mark']
        )

    return bootstrap_results, nearest_incl, dist, data_refresh


def load_prior_candidates_from_patterns(patterns, target_incl,
                                        nearest_fallback=False,
                                        sync_from_yadisk=False):
    if sync_from_yadisk:
        load_from_yadisk(patterns, [], notify=False)

    all_files = []
    for pattern in patterns:
        for filepath in glob.glob(pattern):
            if filepath not in all_files:
                all_files.append(filepath)

    rows = []
    for filepath in all_files:
        try:
            with open(filepath, 'r') as fh:
                for line in fh:
                    parts = line.split()
                    if not parts or parts[0].startswith('#') or len(parts) < 7:
                        continue
                    try:
                        row = [float(value) for value in parts[:7]]
                    except ValueError:
                        continue
                    if (not numpy.all(numpy.isfinite(row)) or row[3] <= 0
                            or row[4] <= 0 or row[6] >= 1e5):
                        continue
                    rows.append(row)
        except FileNotFoundError:
            pass

    if not rows:
        return None, None, len(all_files)

    data = numpy.array(rows)
    if target_incl is None:
        return data, None, len(all_files)
    exact = data[numpy.abs(data[:, 0] - target_incl) <= 0.01]
    if len(exact) > 0:
        return exact, float(target_incl), len(all_files)
    if not nearest_fallback:
        return None, None, len(all_files)

    inclinations = numpy.unique(numpy.round(data[:, 0], 2))
    nearest = float(inclinations[numpy.argmin(numpy.abs(inclinations - target_incl))])
    selected = data[numpy.abs(data[:, 0] - nearest) <= 0.01]
    return selected, nearest, len(all_files)


def seed_q1_from_nearest_q(data, storage_patterns, host_patterns, prior_patterns,
                          bounds_original, seed_patterns=None, resv_dir=None,
                          reserve_eps=0.02, reserve_ttl_sec=7200, output_file=None):
    output_file = output_file or torchFile_result
    data = numpy.empty((0, 7)) if data is None else data.copy()
    results = []
    budget = 10
    if numpy.count_nonzero(data[:, 6] < 10.0) >= 10:
        return data, results
    target_count = len(data) + budget

    def _write(text):
        print(text)
        with open(output_file, 'a') as stream:
            stream.write(text + '\n')

    def key(row):
        return orblib_key(1.0, *row[2:5])[0]

    known = {key(row) for row in data}
    sources = [('out', host_patterns + storage_patterns, False),
               ('canonical-4Ups', prior_patterns, True)]
    if seed_patterns:
        sources.append(('PA46.8', seed_patterns, True))
    groups = []
    for priority, (source, patterns, sync) in enumerate(sources):
        if not patterns:
            continue
        rows, _, _ = load_prior_candidates_from_patterns(
            patterns, None, sync_from_yadisk=sync)
        if rows is None:
            continue
        valid = numpy.ones(len(rows), dtype=bool)
        for j, name in enumerate(('Q', 'gh', 'rh', 'rho0'), start=1):
            lo, hi = bounds_original[name]
            valid &= (rows[:, j] >= lo) & (rows[:, j] <= hi)
        rows = rows[valid & numpy.array([key(row) not in known for row in rows])]
        if len(rows) == 0:
            continue
        distances = numpy.abs(rows[:, 0] - incl)
        if numpy.any(distances <= 0.01):
            source_incl = incl
        else:
            source_incl = float(rows[numpy.argmin(distances), 0])
        rows = rows[numpy.abs(rows[:, 0] - source_incl) <= 0.01]
        nearest = numpy.lexsort((rows[:, 6], numpy.abs(rows[:, 1] - 1.0)))[:24]
        pool = rows[nearest]
        pool = pool[numpy.argsort(pool[:, 6], kind='stable')]
        ranks = numpy.arange(len(pool))
        weights = numpy.exp(-ranks / max(1.0, len(pool) / 3.0))
        order = proc_rng.choice(len(pool), size=len(pool), replace=False,
                                p=weights / weights.sum())
        groups.append((abs(source_incl - incl), priority, source, pool[order]))
    candidates = [(source, row) for _, _, source, pool in sorted(groups, key=lambda g: g[:2])
                  for row in pool]
    _write(f"[Q1 seed] Кандидатов: {len(candidates)}; бюджет: {budget} попыток на процесс; "
           "penalty < 10 не является условием завершения.")
    attempts = 0
    visited = 0
    tried = set()
    for i, (source, row) in enumerate(candidates):
        if i and i % 4 == 0:
            refreshed = _periodic_bootstrap_sync(i, 4, incl, storage_patterns, host_patterns, 0)
            if refreshed is not None:
                data = refreshed
                known.update(key(r) for r in data)
        if attempts >= budget or len(data) >= target_count:
            break
        visited += 1
        candidate_key = key(row)
        if candidate_key in known or candidate_key in tried:
            continue
        tried.add(candidate_key)
        params = dict(Q=1.0, gh=float(row[2]), rh=float(row[3]), rho0=float(row[4]))
        resv_fp, skip = _try_reserve_candidate(
            params, resv_dir, reserve_eps, reserve_ttl_sec, bounds_original)
        if skip:
            continue
        try:
            local, _, _ = load_prior_candidates_from_patterns(host_patterns + storage_patterns, incl)
            if local is not None:
                known.update(key(r) for r in local if r[1] == 1.0)
            if candidate_key in known:
                continue
            attempts += 1
            pc = _params_to_dummy_pc(params, None, bounds_original)
            _write(f"[Q1 seed] {attempts}/{budget}: source={source}, incl={row[0]:.2f}, "
                   f"Q={row[1]:.6g} -> 1, old_penalty={row[6]:.6g}; "
                   f"gh={params['gh']:.6g}, rh={params['rh']:.6g}, rho0={params['rho0']:.6g}")
            penalty = -halo_IC_lib_weights_pca_fixed(
                pc, None, bounds_original, densityStars, datasets, alphah, betah,
                direct_params=params)
            if numpy.isfinite(penalty) and penalty < 1e5:
                results.append(dict(params=params, penalty=penalty, pc=pc))
                data = numpy.vstack([data, [incl, 1.0, params['gh'], params['rh'],
                                           params['rho0'], 0.0, penalty]])
                known.add(candidate_key)
            _write(f"[Q1 seed] Пересчитанный penalty={penalty:.6g}")
        except OrblibBusyError:
            _write('[Q1 seed] Библиотеку строит другой процесс; следующая точка.')
        except Exception as error:
            _write(f'[Q1 seed] Ошибка оценки: {error}')
        finally:
            release_reservation(resv_fp)
    refreshed = _periodic_bootstrap_sync(visited, 1, incl, storage_patterns, host_patterns, 0)
    if refreshed is not None:
        data = refreshed
    _write(f"[Q1 seed] Завершено: попыток={attempts}/{budget}, "
           f"успешных={len(results)}, доступных точек Q=1: {len(data)}.")
    return data, results


def seed_points_from_patterns(seed_patterns, target_incl, bounds_original,
                              n_seed=12, penalty_cutoff_frac=0.5,
                              strategy='best_diverse', rng=None,
                              sync_interval=None, storage_patterns=None,
                              host_patterns=None, min_total_points=None,
                              resv_dir=None, reserve_eps=0.02,
                              reserve_ttl_sec=7200, existing_data=None):
    """
    Формирует начальные точки из АРХИВНЫХ файлов (seed_patterns, например
    PA46.8) для того же target_incl, ПЕРЕСЧИТЫВАЯ penalty с текущей
    (корректной) геометрией.

    Отличие от bootstrap_initial_points_from_nearest_incl:
      - читает строки на ТОМ ЖЕ наклонении target_incl (а не ближайшем),
      - источник — отдельные seed_patterns (не storage/host), поэтому
        устаревшие penalty не попадают в PCA-модель напрямую;
        в модель идут только пересчитанные значения.

    Возвращает: bootstrap_results — list of {'params','penalty','pc'}.
    """
    print("\n" + "=" * 60)
    print(f"SEED из архива (PA46.8) для incl={target_incl:.2f}°")
    print("=" * 60)

    # --- Шаг 1: собрать локальные архивные файлы (без скачивания) ---
    all_files = []
    for pattern in seed_patterns:
        for f in glob.glob(pattern):
            if f not in all_files:
                all_files.append(f)

    if not all_files:
        print("  [seed-pa468] Архивные файлы не найдены.")
        return [], None

    print(f"  [seed-pa468] Файлов: {len(all_files)}")

    def _row_key(r):
        if 'orblib_key' in globals():
            return orblib_key(float(r[1]), float(r[2]), float(r[3]), float(r[4]))[0]
        return f"{float(r[1]):.6g}_{float(r[2]):.6g}_{float(r[3]):.6g}_{float(r[4]):.6g}"

    known_keys = set()
    n_existing = 0
    if existing_data is not None and len(existing_data) > 0:
        n_existing = len(existing_data)
        for r in existing_data:
            known_keys.add(_row_key(r))

    # --- Шаг 2: прочитать строки на ТОМ ЖЕ наклонении ---
    rows_by_key = {}
    for filepath in all_files:
        try:
            with open(filepath, 'r') as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split()
                    if len(parts) < 7:
                        continue
                    try:
                        row = [float(p) for p in parts[:7]]
                    except ValueError:
                        continue
                    if not numpy.all(numpy.isfinite(row)):
                        continue
                    if abs(row[0] - target_incl) > 0.01:
                        continue
                    if row[3] <= 0 or row[4] <= 0:
                        continue
                    if row[6] >= 1e5:
                        continue
                    if not globals().get('Q1', False) and abs(row[1] - 1.0) <= 1e-9:
                        continue
                    if bounds_original and any(
                            not (bounds_original[name][0] <= row[j] <= bounds_original[name][1])
                            for j, name in enumerate(('Q', 'gh', 'rh', 'rho0'), start=1)
                            if name in bounds_original):
                        continue
                    rk = _row_key(row)
                    if rk in known_keys:
                        continue
                    if rk not in rows_by_key or row[6] < rows_by_key[rk][6]:
                        rows_by_key[rk] = row
        except FileNotFoundError:
            pass

    rows = list(rows_by_key.values())
    if not rows:
        print(f"  [seed-pa468] Нет точек на incl={target_incl:.2f}° в архиве.")
        return [], None

    data_seed = numpy.array(rows)
    print(f"  [seed-pa468] Найдено архивных точек: {len(data_seed)}")

    # --- Шаг 3: выбрать кандидатов (ранжируем по СТАРОМУ penalty) ---
    candidates = select_bootstrap_candidates(
        data_seed,
        n_bootstrap         = n_seed,
        penalty_cutoff_frac = penalty_cutoff_frac,
        strategy            = strategy,
        rng                 = rng,
    )
    print(f"  [seed-pa468] Выбрано кандидатов: {len(candidates)}")

    # --- Шаг 4: пересчёт penalty с текущей геометрией ---
    seed_results = []
    n_success = 0
    data_refresh = None   # свежий снимок диска при раннем выходе
    for i, params in enumerate(candidates):
        if min_total_points is not None and n_existing + n_success >= min_total_points:
            break
        resv_fp, skip = _try_reserve_candidate(
            params, resv_dir, reserve_eps, reserve_ttl_sec, bounds_original)
        if skip:
            print(f"    [{i+1}/{len(candidates)}] [reserve] пропуск: "
                  f"точку считает другой процесс")
            data_refresh = _periodic_bootstrap_sync(
                i + 1, sync_interval, target_incl,
                storage_patterns, host_patterns, min_total_points)
            if data_refresh is not None:
                break
            continue
        pc_coords = _params_to_dummy_pc(params, None, bounds_original)
        try:
            y_val = halo_IC_lib_weights_pca_fixed(
                pc_coords,
                None,                       # модели ещё нет
                bounds_original,
                densityStars, datasets, alphah, betah,
                direct_params=params,
            )
            penalty = -y_val
            if numpy.isfinite(penalty) and penalty < 1e5:
                seed_results.append({
                    'params':  params,
                    'penalty': penalty,
                    'pc':      pc_coords,
                })
                n_success += 1
                print(f"    [{i+1}/{len(candidates)}] ✓ penalty={penalty:.6f}")
            else:
                print(f"    [{i+1}/{len(candidates)}] ✗ penalty={penalty:.6f}")
        except OrblibBusyError:
            print(f"    [{i+1}/{len(candidates)}] [orblib] build busy → следующая")
        except Exception as e:
            print(f"    [{i+1}/{len(candidates)}] ✗ ошибка: {e}")
        finally:
            release_reservation(resv_fp)

        if min_total_points is not None and n_existing + n_success >= min_total_points:
            data_refresh = _periodic_bootstrap_sync(
                sync_interval or 1, sync_interval or 1, target_incl,
                storage_patterns, host_patterns, min_total_points)
            break
        data_refresh = _periodic_bootstrap_sync(
            i + 1, sync_interval, target_incl,
            storage_patterns, host_patterns, min_total_points)
        if data_refresh is not None:
            break

    print(f"  [seed-pa468] Пересчитано успешно: {n_success}/{len(candidates)}")
    return seed_results, data_refresh


def _params_to_dummy_pc(params, model_data, bounds_original):
    """
    Вспомогательная функция: создаёт «нормализованные» координаты
    из словаря параметров без PCA-модели.
    Используется как fallback при отсутствии модели.
    """
    param_names = ['Q', 'gh', 'rh', 'rho0']
    coords = []
    for name in param_names:
        lo, hi = bounds_original[name]
        val    = params[name]
        # Нормализация в [-1, 1]
        coords.append(2.0 * (val - lo) / (hi - lo) - 1.0)
    return numpy.array(coords)


def build_initial_pca_from_bootstrap(bootstrap_results,
                                      bounds_original,
                                      n_components=3,
                                      use_log_scale=True,
                                      expand_pca_bounds=2.5,
                                      output_file=None):
    """
    Строит PCA-модель из результатов bootstrap.
    
    Возвращает model_data совместимый с остальным кодом.
    """
    if output_file is None:
        output_file = torchFile_result

    def _write(text):
        print(text)
        with open(output_file, 'a') as f:
            f.write(text + '\n')

    _write(f"\n  [bootstrap PCA] Строим PCA из {len(bootstrap_results)} точек")

    # Собираем массив параметров
    param_names = ['Q', 'gh', 'rh', 'rho0']
    X_raw = numpy.array([
        [r['params'][name] for name in param_names]
        for r in bootstrap_results
    ])
    penalties = numpy.array([r['penalty'] for r in bootstrap_results])

    # Логарифмирование
    if use_log_scale:
        X_tr        = X_raw.copy()
        X_tr[:, 2]  = numpy.log10(numpy.maximum(X_raw[:, 2], 1e-10))
        X_tr[:, 3]  = numpy.log10(numpy.maximum(X_raw[:, 3], 1e-10))
    else:
        X_tr = X_raw

    # Взвешенное масштабирование
    weights       = numpy.exp(-(penalties - penalties.min()) / 0.1)
    weighted_mean = numpy.average(X_tr, weights=weights, axis=0)
    weighted_std  = numpy.sqrt(
        numpy.average((X_tr - weighted_mean)**2,
                       weights=weights, axis=0)
    )
    weighted_std  = numpy.maximum(weighted_std, WeightedScaler.std_floor(bounds_original, use_log_scale))
    weighted_std  = numpy.where(weighted_std < 1e-10, 1.0, weighted_std)
    X_scaled      = (X_tr - weighted_mean) / weighted_std

    # Если точек мало — уменьшаем n_components
    n_comp_actual = min(n_components, len(bootstrap_results) - 1,
                        3 if Q1 else X_raw.shape[1])
    if n_comp_actual < n_components:
        _write(f"  [bootstrap PCA] ВНИМАНИЕ: уменьшаем n_components "
               f"{n_components} → {n_comp_actual} "
               f"(мало точек: {len(bootstrap_results)})")

    pca = PCA(n_components=n_comp_actual)
    pca.fit(X_scaled)
    X_pca = pca.transform(X_scaled)

    pca_bounds_lower = X_pca.min(axis=0) - expand_pca_bounds
    pca_bounds_upper = X_pca.max(axis=0) + expand_pca_bounds

    cumvar = numpy.cumsum(pca.explained_variance_ratio_)
    _write(f"  [bootstrap PCA] Объяснённая дисперсия: "
           f"{pca.explained_variance_ratio_}")
    _write(f"  [bootstrap PCA] Кумулятивная:          {cumvar}")

    # data_good в формате [incl, Q, gh, rh, rho0, Ups, penalty]
    data_good = numpy.hstack([
        numpy.full((len(X_raw), 1), incl),
        X_raw,
        numpy.zeros((len(X_raw), 1)),   # Upsilon (заглушка)
        penalties[:, numpy.newaxis]
    ])

    scaler     = WeightedScaler(weighted_mean, weighted_std)
    model_data = {
        'scaler':           scaler,
        'pca':              pca,
        'X_good':           X_tr,
        'X_raw':            X_raw,
        'use_log_scale':    use_log_scale,
        'pca_bounds_lower': pca_bounds_lower,
        'pca_bounds_upper': pca_bounds_upper,
        'data_good':        data_good,
        'weights':          weights,
    }

    _write(f"  [bootstrap PCA] Модель построена. "
           f"n_components={n_comp_actual}")

    return model_data

# ==============================================================
#  КЛАСС TuRBO ДЛЯ PCA-ПРОСТРАНСТВА
# ==============================================================
class TuRBO_PCA_Fixed:
    def __init__(
        self,
        model_data,
        output_file,
        bounds_original,
        noise_var=0.017**2,
        batch_size=1,
        length_init=0.8,
        length_min=0.5**7,
        length_max=1.6,
        success_tol=3,
        failure_tol=None,
        n_candidates=5000,
        device=torch.device('cpu'),
        dtype=torch.double,
    ):
        self.model_data = model_data
        self.pca = model_data['pca']
        self.bounds_original = bounds_original
        self.n_components = self.pca.n_components_
        
        self.noise_var = noise_var
        self.batch_size = batch_size
        self.length = length_init
        self.length_min = length_min
        self.length_max = length_max
        self.success_tol = success_tol
        self.failure_tol = failure_tol if failure_tol is not None else self.n_components
        self.n_candidates = n_candidates
        self.output_file = output_file 
        self.device = device
        self.dtype = dtype
        
        self.success_count = 0
        self.failure_count = 0
        
        self.pca_bounds_lower = model_data['pca_bounds_lower']
        self.pca_bounds_upper = model_data['pca_bounds_upper']
        self.pca_range = self.pca_bounds_upper - self.pca_bounds_lower
        
        print("\nTuRBO инициализирован {datetime.datetime.now()} :")
        print(f"  n_components = {self.n_components}")
        print(f"  length_init = {self.length}")
        print(f"  PCA bounds: [{self.pca_bounds_lower[0]:.2f}, {self.pca_bounds_upper[0]:.2f}] x ...")
        
        with open(self.output_file , 'a') as f:
            f.write("# TuRBO инициализирован:")
            f.write(f"#  n_components = {self.n_components}")
            f.write(f"#  length_init = {self.length}")
            f.write(f"#  PCA bounds: [{self.pca_bounds_lower[0]:.2f}, {self.pca_bounds_upper[0]:.2f}] x ...")
    
    def _fit_gp(self, X, Y):
        likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-8))
        likelihood.noise = torch.tensor(self.noise_var, dtype=self.dtype)
        
        model = SingleTaskGP(
            train_X=X,
            train_Y=Y,
            likelihood=likelihood,
            input_transform=Normalize(d=self.n_components),
            outcome_transform=Standardize(m=1),
        )
        model.likelihood.noise_covar.raw_noise.requires_grad_(False)
        
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        return model
    
    def _tr_bounds(self, x_center):
        x_center_norm = (x_center - self.pca_bounds_lower) / self.pca_range
        
        half = self.length / 2.0
        lo_norm = torch.clamp(x_center_norm - half, 0.0, 1.0)
        hi_norm = torch.clamp(x_center_norm + half, 0.0, 1.0)
        
        lo = lo_norm * self.pca_range + self.pca_bounds_lower
        hi = hi_norm * self.pca_range + self.pca_bounds_lower
        
        return torch.stack([lo, hi])
    
    def _update_tr(self, y_new_best, y_prev_best):
        rel_improvement = (y_new_best - y_prev_best) / (abs(y_prev_best) + 1e-8)
        
        if rel_improvement > 1e-4:
            self.success_count += 1
            self.failure_count = 0
        else:
            self.failure_count += 1
            self.success_count = 0
        
        if self.success_count >= self.success_tol:
            self.length = min(self.length * 2.0, self.length_max)
            self.success_count = 0
            print(f"  [TuRBO] TR расширена → length = {self.length:.4f}")    
            with open(self.output_file, 'a') as f:
                f.write(f"#  [TuRBO] TR расширена → length = {self.length:.4f}")
        
        if self.failure_count >= self.failure_tol:
            self.length = self.length / 2.0
            self.failure_count = 0
            print(f"  [TuRBO] TR сужена → length = {self.length:.4f}")   
            with open(self.output_file, 'a') as f:
                f.write(f"#  [TuRBO] TR сужена → length = {self.length:.4f}")
    
    def suggest(self, X_obs, Y_obs, X_pending=None):
        best_idx = Y_obs.argmax()
        x_center = X_obs[best_idx]
        tr_bounds = self._tr_bounds(x_center)
        
        model = self._fit_gp(X_obs, Y_obs)
        model.eval()
        
        # X_pending — точки, которые другие процессы уже считают (резервации).
        # q-acquisition штатно уводит предложение в сторону от них.
        acqf = qLogNoisyExpectedImprovement(
            model=model,
            X_baseline=X_obs,
            prune_baseline=True,
            X_pending=X_pending,
        )
        
        X_next, _ = optimize_acqf(
            acq_function=acqf,
            bounds=tr_bounds,
            q=self.batch_size,
            num_restarts=10,
            raw_samples=self.n_candidates,
        )
        return X_next

# ==============================================================
#  ОСНОВНАЯ ФУНКЦИЯ ОПТИМИЗАЦИИ
# ==============================================================
def adaptive_penalty_cutoff(data, target_fraction=0.3, min_points=10, cutoff_start=0.60):
    """
    Выбирает cutoff так, чтобы оставить target_fraction лучших точек.
    Гарантирует, что будет выбрано не менее min_points (чтобы PCA не падал).
    """
    data = numpy.asarray(data)
    penalties = data[:, 6] if data.ndim == 2 else data
    n_total = len(penalties)
    
    # Если всего данных меньше или равно min_points, берем их все
    if n_total <= min_points:
        return numpy.max(penalties)
        
    # Вычисляем порог по числу отбираемых точек
    n_keep = min(n_total, max(min_points,
                              int(numpy.ceil(target_fraction * n_total))))
    sorted_penalties = numpy.sort(penalties)
    cutoff = sorted_penalties[n_keep - 1]
    
    # Пытаемся ограничить порог значением cutoff_start, 
    # НО только если при этом останется хотя бы min_points точек
    if cutoff > cutoff_start:
        if numpy.sum(penalties <= cutoff_start) >= min_points:
            cutoff = cutoff_start
            
    # Финальная проверка: если даже текущий cutoff оставляет слишком мало точек,
    # принудительно берем значение penalty у min_points-ой по счету точки
    if numpy.sum(penalties <= cutoff) < min_points:
        cutoff = sorted_penalties[min_points - 1]
        
    return cutoff

def load_fresh_data_from_files(storage_patterns,host_patterns, incl_filter, 
                                use_log_scale=True,
                                exclude_suffix=hostname_proc,
                                return_full=False,
                                notify=True):
    """
    Читает все доступные файлы результатов прямо сейчас,
    включая файлы параллельных процессов.
    
    files:          базовые файлы (исторические)
    incl_filter:    фильтр по наклонению
    use_log_scale:  логарифмировать rh и rho0
    exclude_suffix: суффикс файлов текущего процесса 
                    (чтобы не читать дважды, если уже в model_data)
    
    Возвращает: X_raw, penalties — все доступные точки
    """
    # --- Шаг 1: скачиваем свежие файлы с Яндекс.Диска ---
    load_from_yadisk(storage_patterns, host_patterns, notify=notify, force_update=True)
    
    # --- Шаг 2: собираем список файлов на диске ---
    all_files = []
    
    for pattern in host_patterns + storage_patterns:
        found = glob.glob(pattern)
        for f in found:
            if f not in all_files:
                # Пропускаем файл текущего процесса если указано
                if exclude_suffix and exclude_suffix in f:
                    continue
                all_files.append(f)
    
    print(f"  [load_fresh] Файлов для чтения: {len(all_files)}")
    for f in all_files:
        print(f"    {f}")
    
    raw = []
    file_counts = {}
    
    for file in all_files:
        count = 0
        try:
            with open(file, 'r') as f_in:
                for line in f_in:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split()
                    if len(parts) < 7:
                        continue
                    try:
                        row = [float(p) for p in parts[:7]]
                        row = [1e6 if numpy.isinf(val) else val 
                               for val in row]
                        # Фильтр по наклонению
                        if abs(row[0] - incl_filter) > 0.01:
                            continue
                        # Фильтр на корректность
                        if row[3] <= 0 or row[4] <= 0:
                            continue
                        if row[6] >= 1e5:   # пропускаем failed runs
                            continue
                        if Q1 and row[1] != 1.0:
                            continue
                        raw.append(row)
                        count += 1
                    except ValueError:
                        continue
        except FileNotFoundError:
            pass
        file_counts[file] = count
    
    print("  [PCA update] Загружено точек по файлам:")
    for fname, cnt in file_counts.items():
        print(f"    {fname}: {cnt}")
    
    if len(raw) == 0:        
        if return_full:
            return None, file_counts
        else:
            return None, None, file_counts
    
    data = numpy.array(raw)
    print(f"  [load_fresh] Итого точек из файлов: {len(data)}")

    # --- Возврат ---
    if return_full:
        # Полный массив: все 7 столбцов [incl, Q, gh, rh, rho0, Ups, penalty]
        return data, file_counts
    else:
        # Только параметры и penalty
        X_raw     = data[:, 1:5]   # Q, gh, rh, rho0
        penalties = data[:, 6]
        return X_raw, penalties, file_counts

def _update_pca_model(model_data, data_good, new_params, new_penalties,
                      bounds_original, use_log_scale, expand_pca_bounds,
                      X_obs, Y_obs, turbo,
                      output_file, dtype, device,
                      # Параметры для чтения файлов:
                      storage_patterns=None,  # паттерны всех файлов хранилища
                      host_patterns=None,     # паттерны файлов своего сервера
                      incl_filter=None,       # фильтр по incl
                      read_parallel=True,     # читать файлы параллельных процессов
                      current_suffix=None,    # суффикс текущего процесса
                      penalty_cutoff=2.0,     # отсечка по penalty
                      target_fraction=0.3,
                      min_points=10,
                      ):
    """
    Пересчёт PCA с учётом:
    1. Всех файлов с диска кроме своего (исторические + параллельные
       + другие серверы) — Вариант А
    2. Буфера новых точек текущего процесса
    Вариант Б (fallback): исторические из model_data + буфер
    """
    param_names = ['Q', 'gh', 'rh', 'rho0']

    def _write(text):
        print(text)
        with open(output_file, 'a') as f:
            f.write(text + '\n')

    _write("\n  [PCA update] Источники данных:")

    # Флаг: удалось ли выполнить Вариант А
    variant_a_ok = False

    # -------------------------------------------------------
    # Вариант А: читаем все файлы заново (исторические +
    #            параллельные + другие серверы),
    #            НО НЕ свой файл (он в буфере new_params).
    #            Дубликаты не удаляем — разные запуски
    #            одних параметров дают разные penalty.
    # -------------------------------------------------------
    if (read_parallel
            and storage_patterns is not None
            and host_patterns    is not None
            and incl_filter      is not None):

        X_raw_files, pen_files, file_counts = load_fresh_data_from_files(
            storage_patterns = storage_patterns,
            host_patterns    = host_patterns,
            incl_filter      = incl_filter,
            use_log_scale    = False,          # сырые данные, логарифм ниже
            exclude_suffix   = current_suffix, # ← свой файл исключён
            return_full      = False,          # нужны только X_raw и penalties
        )

        _write("    Режим А: все файлы (кроме своего) + текущий буфер")
        _write(f"    Прочитано файлов: {len(file_counts)}")
        for fname, cnt in file_counts.items():
            _write(f"      {fname}: {cnt} строк")

        parts_X   = []
        parts_pen = []

        if X_raw_files is not None and len(X_raw_files) > 0:
            parts_X.append(X_raw_files)
            parts_pen.append(pen_files)
            _write(f"    Из файлов (все кроме своего): {len(pen_files)}")
        else:
            _write("    Из файлов: 0 (нет данных)")

        if len(new_params) > 0:
            X_raw_new = numpy.array(
                [[p[name] for name in param_names] for p in new_params]
            )
            pen_new   = numpy.array(new_penalties)
            parts_X.append(X_raw_new)
            parts_pen.append(pen_new)
            _write(f"    Из буфера своего процесса:    {len(pen_new)}")
        else:
            _write("    Из буфера своего процесса:    0")

        if len(parts_X) > 0:
            X_raw_all = numpy.vstack(parts_X)
            pen_all   = numpy.hstack(parts_pen)
            # Дубликаты НЕ удаляем — разные запуски одних параметров
            # могут давать разные значения penalty (статистический шум)
            _write(f"    Итого точек для PCA:          {len(pen_all)}")

            if len(pen_all) >= 5:
                variant_a_ok = True
            else:
                _write("    Мало точек, переключаемся на вариант Б")
        else:
            _write("    Нет данных ни из файлов, ни из буфера, "
                   "переключаемся на вариант Б")
    else:
        missing = []
        if storage_patterns is None: missing.append("storage_patterns")
        if host_patterns    is None: missing.append("host_patterns")
        if incl_filter      is None: missing.append("incl_filter")
        if not read_parallel:        missing.append("read_parallel=False")
        _write(f"    Вариант А недоступен: {', '.join(missing)}")

    # -------------------------------------------------------
    # Вариант Б: только исторические из model_data + буфер
    # (fallback если Вариант А не удался)
    # -------------------------------------------------------
    if not variant_a_ok:
        _write("    Режим Б: исторические из model_data + текущий буфер")

        X_raw_hist = model_data['X_raw']
        pen_hist   = model_data['data_good'][:, 6]
        _write(f"    Исторических точек: {len(pen_hist)}")

        if len(new_params) > 0:
            X_raw_new = numpy.array(
                [[p[name] for name in param_names] for p in new_params]
            )
            pen_new   = numpy.array(new_penalties)
            X_raw_all = numpy.vstack([X_raw_hist, X_raw_new])
            pen_all   = numpy.hstack([pen_hist,   pen_new  ])
            _write(f"    Из буфера своего процесса: {len(pen_new)}")
        else:
            X_raw_all = X_raw_hist
            pen_all   = pen_hist
            _write("    Из буфера своего процесса: 0")

        _write(f"    Всего точек: {len(pen_all)}")

    # -------------------------------------------------------
    # Фильтр по penalty_cutoff
    # -------------------------------------------------------
    adaptive_cutoff = adaptive_penalty_cutoff(
        pen_all,
        target_fraction=target_fraction,
        min_points=min_points,
        cutoff_start=penalty_cutoff,
    )
    mask      = pen_all <= adaptive_cutoff
    X_raw_all = X_raw_all[mask]
    pen_all   = pen_all[mask]
    _write(f"    Адаптивный penalty cutoff: {adaptive_cutoff:.4f} "
           f"(лучшие {target_fraction*100:.0f}%, минимум {min_points})")
    _write(f"    После фильтра penalty≤{adaptive_cutoff}: {len(pen_all)} точек")

    if len(pen_all) < 5:
        _write("    ВНИМАНИЕ: мало точек для PCA, пропускаем обновление")
        return model_data, X_obs, Y_obs, turbo

    # -------------------------------------------------------
    # Логарифмирование
    # -------------------------------------------------------
    if use_log_scale:
        X_tr_all        = X_raw_all.copy()
        X_tr_all[:, 2]  = numpy.log10(numpy.maximum(X_raw_all[:, 2], 1e-10))
        X_tr_all[:, 3]  = numpy.log10(numpy.maximum(X_raw_all[:, 3], 1e-10))
    else:
        X_tr_all = X_raw_all

    # -------------------------------------------------------
    # Взвешенное масштабирование и PCA
    # -------------------------------------------------------
    weights       = numpy.exp(-(pen_all - pen_all.min()) / 0.1)
    weighted_mean = numpy.average(X_tr_all, weights=weights, axis=0)
    weighted_std  = numpy.sqrt(
        numpy.average((X_tr_all - weighted_mean)**2,
                       weights=weights, axis=0)
    )
    weighted_std  = numpy.maximum(weighted_std, WeightedScaler.std_floor(bounds_original, use_log_scale))
    weighted_std  = numpy.where(weighted_std < 1e-10, 1.0, weighted_std)
    X_scaled_all  = (X_tr_all - weighted_mean) / weighted_std

    n_components  = model_data['pca'].n_components_
    pca_new       = PCA(n_components=n_components)
    pca_new.fit(X_scaled_all)
    X_pca_all     = pca_new.transform(X_scaled_all)

    # -------------------------------------------------------
    # Новые границы PCA
    # -------------------------------------------------------
    pca_bounds_lower = X_pca_all.min(axis=0) - expand_pca_bounds
    pca_bounds_upper = X_pca_all.max(axis=0) + expand_pca_bounds

    # -------------------------------------------------------
    # Логируем изменение PCA
    # -------------------------------------------------------
    cumvar = numpy.cumsum(pca_new.explained_variance_ratio_)
    _write("\n  [PCA update] Обновлённая дисперсия:")
    for i, (ev, cv) in enumerate(
            zip(pca_new.explained_variance_ratio_, cumvar)):
        _write(f"    PC{i+1}: {ev:.4f}  cumul={cv:.4f}")

    _write("\n  [PCA update] Изменение границ PCA:")
    for i in range(n_components):
        old_lo = model_data['pca_bounds_lower'][i]
        old_hi = model_data['pca_bounds_upper'][i]
        _write(f"    PC{i+1}: [{old_lo:.3f}, {old_hi:.3f}]"
               f" → [{pca_bounds_lower[i]:.3f}, {pca_bounds_upper[i]:.3f}]")

    # -------------------------------------------------------
    # Формируем data_good_new
    # -------------------------------------------------------
    _incl = incl_filter if incl_filter is not None else 90.0
    data_good_new = numpy.hstack([
        numpy.full((len(X_raw_all), 1), _incl),
        X_raw_all,
        numpy.zeros((len(X_raw_all), 1)),   # Upsilon (заглушка)
        pen_all[:, numpy.newaxis]
    ])

    scaler_new     = WeightedScaler(weighted_mean, weighted_std)
    model_data_new = {
        'scaler':           scaler_new,
        'pca':              pca_new,
        'X_good':           X_tr_all,
        'X_raw':            X_raw_all,
        'use_log_scale':    use_log_scale,
        'pca_bounds_lower': pca_bounds_lower,
        'pca_bounds_upper': pca_bounds_upper,
        'data_good':        data_good_new,
        'weights':          weights,
    }

    # -------------------------------------------------------
    # Пересчёт X_obs в новом PCA-пространстве
    # -------------------------------------------------------
    X_obs_np  = X_obs.cpu().numpy()
    X_obs_new = numpy.zeros_like(X_obs_np)
    n_failed  = 0

    for i in range(len(X_obs_np)):
        try:
            params_i     = pca_to_params_fixed(
                X_obs_np[i], model_data, bounds_original
            )
            X_obs_new[i] = params_to_pca_fixed(params_i, model_data_new)
        except Exception:
            X_obs_new[i] = X_obs_np[i]   # fallback: оставляем как есть
            n_failed     += 1

    if n_failed > 0:
        _write(f"  [PCA update] ВНИМАНИЕ: не удалось перепроецировать "
               f"{n_failed}/{len(X_obs_np)} точек (использован fallback)")

    X_obs_new_t = torch.tensor(X_obs_new, dtype=dtype, device=device)

    # -------------------------------------------------------
    # Обновляем TuRBO
    # -------------------------------------------------------
    turbo.pca_bounds_lower = pca_bounds_lower
    turbo.pca_bounds_upper = pca_bounds_upper
    turbo.pca_range        = pca_bounds_upper - pca_bounds_lower
    turbo.model_data       = model_data_new

    _write(f"  [PCA update] Готово. "
           f"Вариант: {'А' if variant_a_ok else 'Б'}, "
           f"точек: {len(pen_all)}")

    return model_data_new, X_obs_new_t, Y_obs, turbo

def _generate_random_initial_points(bounds_original, n_points,
                                     output_file=None,
                                     sync_interval=None,
                                     storage_patterns=None,
                                     host_patterns=None,
                                     min_total_points=None,
                                     resv_dir=None,
                                     reserve_eps=0.02,
                                     reserve_ttl_sec=7200):
    """
    Последний резерв: вычисляет penalty для случайных точек
    из пространства параметров (Latin Hypercube Sampling).
    
    Возвращает:
        data            : numpy.ndarray shape (N, 7)
        bootstrap_results: list of dict
    """
    if output_file is None:
        output_file = torchFile_result

    def _write(text):
        print(text)
        with open(output_file, 'a') as f:
            f.write(text + '\n')

    _write(f"\n  [random init] Генерация {n_points} случайных точек "
           f"(Latin Hypercube)")

    param_names = ['gh', 'rh', 'rho0'] if Q1 else ['Q', 'gh', 'rh', 'rho0']

    # Latin Hypercube Sampling.
    # Per-process RNG (proc_rng) instead of a fixed seed → each parallel worker
    # generates a DIFFERENT random fallback set (Goal 0: no duplicate init points).
    rng      = proc_rng
    n_params = len(param_names)
    # Разбиваем [0,1]^n на n_points равных ячеек по каждому измерению
    lhs = numpy.zeros((n_points, n_params))
    for j in range(n_params):
        perm       = rng.permutation(n_points)
        lhs[:, j]  = (perm + rng.random(n_points)) / n_points

    # Масштабируем в пространство параметров
    candidates = []
    for i in range(n_points):
        params = {'Q': 1.0} if Q1 else {}
        for j, name in enumerate(param_names):
            lo, hi       = bounds_original[name]
            params[name] = lo + lhs[i, j] * (hi - lo)
        candidates.append(params)

    _write(f"  {'#':>3s}  {'Q':>8s}  {'gh':>8s}  "
           f"{'rh':>8s}  {'rho0':>8s}")
    _write(f"  {'-'*45}")
    for i, c in enumerate(candidates):
        _write(f"  {i+1:3d}  {c['Q']:8.4f}  {c['gh']:8.4f}  "
               f"  {c['rh']:8.4f}  {c['rho0']:8.4f}")

    # Вычисляем penalty
    bootstrap_results = []
    data_refresh = None   # свежий снимок диска при раннем выходе
    for i, params in enumerate(candidates):
        _write(f"\n  [{i+1}/{n_points}] Вычисление penalty...")
        resv_fp, skip = _try_reserve_candidate(
            params, resv_dir, reserve_eps, reserve_ttl_sec, bounds_original)
        if skip:
            _write("    [reserve] пропуск: точку считает другой процесс")
            data_refresh = _periodic_bootstrap_sync(
                i + 1, sync_interval, incl,
                storage_patterns, host_patterns, min_total_points)
            if data_refresh is not None:
                break
            continue
        # Dummy PCA-координаты (нормализованные параметры)
        pc_coords = _params_to_dummy_pc(params, None, bounds_original)
        try:
            y_val   = halo_IC_lib_weights_pca_fixed(
                pc_coords, None, bounds_original,
                densityStars, datasets, alphah, betah,
                # НОВОЕ: прямые параметры
                direct_params=params,
            )
            penalty = -y_val
            if numpy.isfinite(penalty) and penalty < 1e5:
                bootstrap_results.append({
                    'params':  params,
                    'penalty': penalty,
                    'pc':      pc_coords,
                })
                _write(f"    ✓ penalty={penalty:.6f}")
        except OrblibBusyError:
            _write("    [orblib] build busy → следующая случайная точка")
        except Exception as e:
            _write(f"    ✗ Ошибка: {e}")
        finally:
            release_reservation(resv_fp)

        data_refresh = _periodic_bootstrap_sync(
            i + 1, sync_interval, incl,
            storage_patterns, host_patterns, min_total_points)
        if data_refresh is not None:
            break

    if not bootstrap_results:
        return numpy.empty((0, 7)), [], data_refresh

    rows = numpy.array([
        [incl,
         r['params']['Q'],  r['params']['gh'],
         r['params']['rh'], r['params']['rho0'],
         0.0,               r['penalty']]
        for r in bootstrap_results
    ])
    _write(f"\n  [random init] Успешно: {len(rows)}/{n_points}")
    return rows, bootstrap_results, data_refresh

def run_pca_optimization(
    storage_patterns=None,   # паттерны всех файлов из хранилища
    host_patterns=None,      # паттерны файлов своего сервера
    n_components=4,
    n_iter=30,
    target_fraction=0.3,
    cutoff_start=0.6,
    length_init=0.8,
    use_log_scale=True,
    expand_pca_bounds=2.5,
    output_file=None,
    resume=True,
    pca_update_interval=15,
    seed_patterns=None,      # архивные паттерны (PA46.8) для начальных точек
    prior_patterns=None,     # canonical 4Ups — только параметры prior
    seed_from_pa468=False,   # включить seed из архива (penalty пересчитывается)
    reserve_points=True,     # резервировать точки (защита от дублей внутри VM)
    reserve_eps=0.02,        # порог «одинаковости» в нормированном простр-ве
    reserve_ttl_sec=7200,    # TTL резервации (протухание после смерти процесса)
    reserve_max_retries=8    # сколько раз возмущать кандидат при коллизии
):
    global best_overall_Upsilon, best_overall_target, number_of_find_w_U
    global number_of_h_IC_lw, hostname_proc
    global densityStars, datasets, incl, alphah, betah
    global checkpoint_for_stop

    _resume_initial = False
    checkpoint_for_stop = globals().get('save_initial_checkpoint')
    _checkpoint_path = f'checkpoint_{hostname_proc}.pkl'
    if globals().get('orblib_store') is not None:
        if not resume and os.path.exists(_checkpoint_path):
            _complete = orblib_store.control / f'complete_{hostname_proc}'
            with open(_checkpoint_path, 'rb') as stream:
                _checkpoint_hash = hashlib.file_digest(stream, 'md5').hexdigest()
            if not _complete.exists() or _complete.read_text() != _checkpoint_hash:
                raise RuntimeError('Unfinished checkpoint exists; use --resume')
        if resume and os.path.exists(_checkpoint_path):
            with open(_checkpoint_path, 'rb') as stream:
                _saved = pickle.load(stream)
            if _saved.get('incl', incl) != incl or _saved.get('q1', Q1) != Q1:
                raise ValueError('Checkpoint mode/incl mismatch')
            if _saved.get('evaluation_context', EVALUATION_CONTEXT) != EVALUATION_CONTEXT:
                raise ValueError('Checkpoint observation/numerical context mismatch')
            _resume_initial = _saved.get('phase') == 'initial'
            if not _resume_initial and not Q1 and 'params_obs' not in _saved:
                raise ValueError('Legacy free-Q checkpoint lacks physical parameters; unsafe PCA resume')
            if 'rng_state' in _saved:
                proc_rng.bit_generator.state = _saved['rng_state']
            _ups_recent[:] = _saved.get('ups_recent', [])
        check_storage_stop()
    elif resume and os.path.exists(_checkpoint_path):
        try:
            with open(_checkpoint_path, 'rb') as stream:
                _resume_initial = pickle.load(stream).get('phase') == 'initial'
        except Exception:
            pass

    if Q1:
        n_components = min(n_components, 3)
    if output_file is None:
        output_file = torchFile_result
    if storage_patterns is None:
        storage_patterns = ["4UpsBoTorch_Sersic.txt",
                            "4UpsBoTorch_PCA_Sersic_*.txt"]
    if host_patterns is None:
        host_patterns = [
            f"4UpsBoTorch_PCA_Sersic_{_hostname_env}.txt",
            f"4UpsBoTorch_PCA_Sersic_{_hostname_env}_p*.txt",
        ]
    if prior_patterns is None:
        prior_patterns = prior_seed_patterns

    def _write(text):
        """Вспомогательная функция: печать + запись в файл."""
        print(text)
        with open(output_file, 'a') as f:
            f.write(text + '\n')

    # --- Заголовок лога ---
    _write("# TuRBO-PCA Optimization Log")
    _write(f"# Server: {hostname_proc}")
    _write(f"# Start: {datetime.datetime.now()}")
    _write(f"# storage_patterns: {storage_patterns}")
    _write(f"# host_patterns:    {host_patterns}")
    _write(f"# Iterations planned: {n_iter}")
    _write(f"# PCA components: {n_components}")
    _write(f"# Target fraction: {target_fraction}")
    _write(f"# Expand bounds by: {expand_pca_bounds}")
    _write("")

    best_overall_Upsilon = None
    best_overall_target  = -float('inf')
    number_of_find_w_U   = 0
    number_of_h_IC_lw    = 0

    bounds_original = {
        'Q':   (0.05, 2.5),
        'gh':  (0.0,  1.6),
        'rh':  (0.5,  30.0),
        'rho0':(1.0, 120.0),     # experimental floor (DECISIONS 2026-11-27 Q41: 3; 2026-11-29: 1); production keeps 10
    }

    # --- Каталог резерваций (общий для процессов одной VM) ---
    resv_dir = reservation_dir(incl) if reserve_points else None
    if reserve_points:
        _write(f"\nРезервирование точек включено: dir={resv_dir}, "
               f"eps={reserve_eps}, ttl={reserve_ttl_sec}s")

    # ==============================================================
    # ШАГ 1: ЗАГРУЗКА ДАННЫХ через load_fresh_data_from_files
    # ==============================================================
    _write("\n" + "=" * 60)
    _write("ЗАГРУЗКА ДАННЫХ И РАСЧЁТ АДАПТИВНОГО CUTOFF")
    _write("=" * 60)

    MIN_POINTS_FOR_PCA = 10  # минимум точек для построения PCA
    # Интервал (в точках) периодической выгрузки/проверки параллельных
    # результатов во время фазы начальных точек (минимальный вариант).
    bootstrap_sync_interval = 4

    # Читаем ВСЕ файлы включая свой (exclude_suffix=None),
    # так как это начальная загрузка — нужна полная история
    data, file_counts = load_fresh_data_from_files(
        storage_patterns = storage_patterns,
        host_patterns    = host_patterns,
        incl_filter      = incl,
        use_log_scale    = False,      # сырые данные, логарифм применим позже
        exclude_suffix   = None,       # читаем все файлы включая свой
        return_full      = True,       # нужен полный массив [7 столбцов]
    )

    # --- Отчёт по загруженным файлам ---
    _write(f"\nПрочитано файлов: {len(file_counts)}")
    for fname, cnt in file_counts.items():
        _write(f"  {fname}: {cnt} строк")

    # --- Проверяем достаточность данных ---
    n_have = len(data) if data is not None else 0
    data_sufficient = (n_have >= MIN_POINTS_FOR_PCA)


    # ==============================================================
    # ШАГ 1b: BOOTSTRAP если данных нет или мало
    # ==============================================================
    bootstrap_results   = []   # результаты bootstrap (могут быть пустыми)
    nearest_incl_used   = None
    dist_used           = float('inf')

    if Q1:
        if not (resume and not _resume_initial and os.path.exists(f"checkpoint_{hostname_proc}.pkl")):
            data, bootstrap_results = seed_q1_from_nearest_q(
                data, storage_patterns, host_patterns, prior_patterns, bounds_original,
                seed_patterns=seed_patterns if seed_from_pa468 else None,
                resv_dir=resv_dir, reserve_eps=reserve_eps, reserve_ttl_sec=reserve_ttl_sec,
                output_file=output_file)
        n_have = len(data) if data is not None else 0
        if n_have < MIN_POINTS_FOR_PCA:
            data_lhs, lhs_results, lhs_refresh = _generate_random_initial_points(
                bounds_original, MIN_POINTS_FOR_PCA - n_have, output_file=output_file,
                sync_interval=bootstrap_sync_interval, storage_patterns=storage_patterns,
                host_patterns=host_patterns, min_total_points=MIN_POINTS_FOR_PCA,
                resv_dir=resv_dir, reserve_eps=reserve_eps, reserve_ttl_sec=reserve_ttl_sec)
            data = (lhs_refresh if lhs_refresh is not None else
                    numpy.vstack([data, data_lhs]) if n_have else data_lhs)
            bootstrap_results.extend(lhs_results)
        n_have = len(data) if data is not None else 0
        data_sufficient = n_have >= MIN_POINTS_FOR_PCA
        _write(f"[Q1 init] Доступно {n_have} корректных точек; "
               "порог penalty < 10 для старта PCA не требуется.")

    if not data_sufficient and not Q1:
        _write(f"\nДанных для incl={incl} недостаточно "
               f"({n_have} < {MIN_POINTS_FOR_PCA}).")

        # --- Источник 0 (опц.): SEED из архива PA46.8 на том же incl ---
        # Penalty пересчитывается с корректной геометрией; устаревшие penalty
        # в PCA-модель не попадают.
        if seed_from_pa468 and seed_patterns:
            _write("Источник начальных точек: архив PA46.8 "
                   "(penalty пересчитывается)...")
            n_seed = (24 if n_have == 0
                      else max(8, MIN_POINTS_FOR_PCA - n_have + 3))
            seed_results, seed_refresh = seed_points_from_patterns(
                seed_patterns       = seed_patterns,
                target_incl         = incl,
                bounds_original     = bounds_original,
                n_seed              = n_seed,
                penalty_cutoff_frac = 0.8,
                strategy            = 'best_diverse',
                rng                 = proc_rng,
                sync_interval       = bootstrap_sync_interval,
                storage_patterns    = storage_patterns,
                host_patterns       = host_patterns,
                min_total_points    = MIN_POINTS_FOR_PCA,
                resv_dir            = resv_dir,
                reserve_eps         = reserve_eps,
                reserve_ttl_sec     = reserve_ttl_sec,
            )
            if seed_results:
                bootstrap_results = seed_results
                seed_rows = numpy.array([
                    [incl,
                     r['params']['Q'],  r['params']['gh'],
                     r['params']['rh'], r['params']['rho0'],
                     0.0,               r['penalty']]
                    for r in seed_results
                ])
                if seed_refresh is not None:
                    data = seed_refresh
                    _write(f"  Ранний выход seed: свежий снимок диска "
                           f"— {len(data)} точек (свои + параллельные)")
                elif data is not None and len(data) > 0:
                    data = numpy.vstack([data, seed_rows])
                else:
                    data = seed_rows
                _write(f"  SEED PA46.8 дал {len(seed_results)} точек, "
                       f"всего {len(data)}")
                n_have          = len(data) if data is not None else 0
                data_sufficient = (n_have >= MIN_POINTS_FOR_PCA)

        if not data_sufficient and prior_patterns:
            _write("Источник начальных точек: prior_patterns "
                   "(орбиты и penalty пересчитываются)...")
            n_seed = (24 if n_have == 0
                      else max(8, MIN_POINTS_FOR_PCA - n_have + 3))
            seed_results, seed_refresh = seed_points_from_patterns(
                seed_patterns       = prior_patterns,
                target_incl         = incl,
                bounds_original     = bounds_original,
                n_seed              = n_seed,
                penalty_cutoff_frac = 0.3,
                strategy            = 'best_diverse',
                rng                 = proc_rng,
                sync_interval       = bootstrap_sync_interval,
                storage_patterns    = storage_patterns,
                host_patterns       = host_patterns,
                min_total_points    = MIN_POINTS_FOR_PCA,
                resv_dir            = resv_dir,
                reserve_eps         = reserve_eps,
                reserve_ttl_sec     = reserve_ttl_sec,
                existing_data       = data,
            )
            if seed_results:
                bootstrap_results = (bootstrap_results or []) + seed_results
                seed_rows = numpy.array([
                    [incl,
                     r['params']['Q'],  r['params']['gh'],
                     r['params']['rh'], r['params']['rho0'],
                     0.0,               r['penalty']]
                    for r in seed_results
                ])
                if seed_refresh is not None:
                    data = seed_refresh
                    _write(f"  Ранний выход prior-seed: свежий снимок диска "
                           f"— {len(data)} точек (свои + параллельные)")
                elif data is not None and len(data) > 0:
                    data = numpy.vstack([data, seed_rows])
                else:
                    data = seed_rows
                _write(f"  SEED prior_patterns дал {len(seed_results)} точек, "
                       f"всего {len(data)}")
                n_have          = len(data) if data is not None else 0
                data_sufficient = (n_have >= MIN_POINTS_FOR_PCA)

    if not data_sufficient and not Q1:
        _write("Запускаем bootstrap из ближайшего наклонения...")

        send_notification(
            f"Bootstrap для incl={incl:.2f}°\n"
            f"Данных: {n_have} (нужно ≥ {MIN_POINTS_FOR_PCA})\n"
            f"Ищем ближайшее наклонение...",
            title=f"Galaxy {hostname_proc}: Bootstrap",
            priority='default',
            tags=['hourglass_flowing_sand']
        )

        # Сколько точек пересчитать:
        # если данных совсем нет — берём 24 (запас на гонку резерваций
        # между параллельными процессами), иначе добираем
        # до MIN_POINTS_FOR_PCA + 3 запасных
        n_boot = (24 if n_have == 0
                  else max(8, MIN_POINTS_FOR_PCA - n_have + 3))

        bootstrap_results, nearest_incl_used, dist_used, data_refresh = \
            bootstrap_initial_points_from_nearest_incl(
                storage_patterns    = storage_patterns,
                host_patterns       = host_patterns,
                target_incl         = incl,
                model_data_template = None,   # модели ещё нет
                bounds_original     = bounds_original,
                n_bootstrap         = n_boot,
                penalty_cutoff_frac = 0.8,
                strategy            = 'best_diverse',
                max_dist_warn       = 20.0,
                rng                 = proc_rng,
                sync_interval       = bootstrap_sync_interval,
                min_total_points    = MIN_POINTS_FOR_PCA,
                resv_dir            = resv_dir,
                reserve_eps         = reserve_eps,
                reserve_ttl_sec     = reserve_ttl_sec,
            )

        if bootstrap_results:
            _write(f"\n  Bootstrap дал {len(bootstrap_results)} точек "
                   f"(из incl={nearest_incl_used:.2f}°, "
                   f"dist={dist_used:.1f}°)")

            # Формируем строки в формате [incl, Q, gh, rh, rho0, Ups, penalty]
            boot_rows = numpy.array([
                [incl,
                 r['params']['Q'],  r['params']['gh'],
                 r['params']['rh'], r['params']['rho0'],
                 0.0,               r['penalty']]
                for r in bootstrap_results
            ])

            # Ранний выход: свежий снимок диска уже содержит наши
            # bootstrap-точки (записаны в UpsFile) + параллельные —
            # каждый файл прочитан один раз, без двойного счёта.
            if data_refresh is not None:
                data = data_refresh
                _write(f"  Ранний выход bootstrap: свежий снимок диска "
                       f"— {len(data)} точек (свои + параллельные)")
            # Объединяем с имеющимися данными (если есть)
            elif data is not None and len(data) > 0:
                data = numpy.vstack([data, boot_rows])
                _write(f"  Объединено: {len(data)} точек "
                       f"(исходные + bootstrap)")
            else:
                data = boot_rows
                _write(f"  Только bootstrap: {len(data)} точек")

        else:
            _write("  Bootstrap не дал результатов.")
            _write("  Генерируем случайные начальные точки (LHS)...")

            # Последний резерв: Latin Hypercube Sampling
            data_lhs, bootstrap_results, lhs_refresh = \
                _generate_random_initial_points(
                    bounds_original  = bounds_original,
                    n_points         = MIN_POINTS_FOR_PCA,
                    output_file      = output_file,
                    sync_interval    = bootstrap_sync_interval,
                    storage_patterns = storage_patterns,
                    host_patterns    = host_patterns,
                    min_total_points = MIN_POINTS_FOR_PCA,
                    resv_dir         = resv_dir,
                    reserve_eps      = reserve_eps,
                    reserve_ttl_sec  = reserve_ttl_sec,
                )
            if lhs_refresh is not None:
                data = lhs_refresh
                _write(f"  Ранний выход random-LHS: свежий снимок диска "
                       f"— {len(data)} точек (свои + параллельные)")
            elif data is not None and len(data) > 0:
                data = numpy.vstack([data, data_lhs])
            else:
                data = data_lhs

        # Обновляем флаг после всех попыток
        n_have          = len(data) if data is not None else 0
        data_sufficient = (n_have >= MIN_POINTS_FOR_PCA)

        # Финальный фолбэк: если после bootstrap точек всё ещё мало
        # (гонка резерваций между параллельными процессами выбила почти
        # все кандидаты в skip — как в случае p1/p5), досчитываем
        # недостающее через LHS, чтобы процесс не падал, а добирал сам.
        if not data_sufficient:
            n_deficit = MIN_POINTS_FOR_PCA - n_have
            _write(f"  Недобор после bootstrap: {n_have} < "
                   f"{MIN_POINTS_FOR_PCA}. LHS-добор {n_deficit} точек...")
            data_lhs, lhs_results, lhs_refresh = \
                _generate_random_initial_points(
                    bounds_original  = bounds_original,
                    n_points         = n_deficit,
                    output_file      = output_file,
                    sync_interval    = bootstrap_sync_interval,
                    storage_patterns = storage_patterns,
                    host_patterns    = host_patterns,
                    min_total_points = MIN_POINTS_FOR_PCA,
                    resv_dir         = resv_dir,
                    reserve_eps      = reserve_eps,
                    reserve_ttl_sec  = reserve_ttl_sec,
                )
            if lhs_refresh is not None:
                data = lhs_refresh
                _write(f"  Ранний выход LHS-добора: свежий снимок диска "
                       f"— {len(data)} точек (свои + параллельные)")
            elif data is not None and len(data) > 0:
                data = numpy.vstack([data, data_lhs])
            else:
                data = data_lhs
            if lhs_results:
                bootstrap_results = (bootstrap_results or []) + lhs_results
            n_have          = len(data) if data is not None else 0
            data_sufficient = (n_have >= MIN_POINTS_FOR_PCA)

    if not data_sufficient:
        raise ValueError(
            f"Не удалось набрать достаточно начальных точек "
            f"для incl={incl} "
            f"(есть {n_have}, нужно ≥ {MIN_POINTS_FOR_PCA})."
        )

    # Фильтр на корректность для логарифмирования
    if use_log_scale:
        mask_valid = (data[:, 3] > 0) & (data[:, 4] > 0)
        n_dropped  = numpy.sum(~mask_valid)
        if n_dropped > 0:
            _write(f"  Отброшено точек с rh<=0 или rho0<=0: {n_dropped}")
        data = data[mask_valid]

    _write(f"Загружено строк (incl={incl}): {len(data)}")

    # --- Сортировка по penalty ---
    data_sort = data[numpy.argsort(data[:, 6])]
    if (Q1 or globals().get('orblib_store') is not None) and data_sort[0, 5] > 0 and -data_sort[0, 6] > best_overall_target:
        best_overall_target = -float(data_sort[0, 6])
        best_overall_Upsilon = float(data_sort[0, 5])
    _write(f"Диапазон penalty: [{data_sort[:, 6].min():.4f}, "
           f"{data_sort[:, 6].max():.4f}]")

    # --- Адаптивный cutoff ---
    penalty_cutoff = adaptive_penalty_cutoff(
        data_sort,
        target_fraction=target_fraction,
        cutoff_start=cutoff_start
    )
    _write(f"Адаптивный penalty cutoff: {penalty_cutoff:.4f}"
           f" (оставляем {target_fraction*100:.0f}% лучших точек)")

    # ==============================================================
    # ШАГ 2: ПОСТРОЕНИЕ PCA-МОДЕЛИ
    # ==============================================================
    _write("\n" + "=" * 60)
    _write("ПОСТРОЕНИЕ PCA-МОДЕЛИ")
    _write("=" * 60)

    mask_good = data_sort[:, 6] <= penalty_cutoff
    data_good = data_sort[mask_good]
    _write(f"Точек с penalty ≤ {penalty_cutoff}: {len(data_good)}")

    X_raw = data_good[:, 1:5].copy()   # Q, gh, rh, rho0

    if use_log_scale:
        X_transformed        = X_raw.copy()
        X_transformed[:, 2]  = numpy.log10(X_raw[:, 2])
        X_transformed[:, 3]  = numpy.log10(X_raw[:, 3])
        _write("Используется логарифмическое масштабирование для rh и rho0")
    else:
        X_transformed = X_raw

    weights       = numpy.exp(-(data_good[:, 6] - data_good[:, 6].min()) / 0.1)
    weighted_mean = numpy.average(X_transformed, weights=weights, axis=0)
    weighted_std  = numpy.sqrt(
        numpy.average((X_transformed - weighted_mean)**2,
                       weights=weights, axis=0)
    )
    weighted_std  = numpy.maximum(weighted_std, WeightedScaler.std_floor(bounds_original, use_log_scale))
    weighted_std  = numpy.where(weighted_std < 1e-10, 1.0, weighted_std)
    X_scaled      = (X_transformed - weighted_mean) / weighted_std

    # Если точек мало (bootstrap) — уменьшаем n_components
    n_comp_actual = min(n_components, len(data_good) - 1, X_raw.shape[1])
    if n_comp_actual < n_components:
        _write(f"  ВНИМАНИЕ: уменьшаем n_components "
               f"{n_components} → {n_comp_actual} "
               f"(мало точек: {len(data_good)})")

    pca = PCA(n_components=n_comp_actual)
    pca.fit(X_scaled)

    _write("\n" + "=" * 55)
    if bootstrap_results:
        if nearest_incl_used is not None:
            _write(f"PCA-модель построена на основе bootstrap "
                   f"(incl={nearest_incl_used:.2f}° → {incl:.2f}°):")
        else:
            _write(f"PCA-модель построена на основе bootstrap "
                   f"(incl={incl:.2f}°):")
    else:
        _write("PCA-модель построена (взвешенная, 4 параметра):")
    _write("=" * 55)


    cumvar = numpy.cumsum(pca.explained_variance_ratio_)
    for i, (ev, cv) in enumerate(zip(pca.explained_variance_ratio_, cumvar)):
        bar = '█' * int(ev * 40)
        _write(f"  PC{i+1}: {ev:6.3f}  cumul={cv:6.3f}  {bar}")
    _write(f"  Итого объяснено: {cumvar[-1]:.4f}")

    X_pca            = pca.transform(X_scaled)
    pca_bounds_lower = X_pca.min(axis=0) - expand_pca_bounds
    pca_bounds_upper = X_pca.max(axis=0) + expand_pca_bounds

    _write("\nГраницы в PCA-пространстве:")
    for i in range(n_comp_actual):
        _write(f"  PC{i+1}: [{pca_bounds_lower[i]:.3f}, "
               f"{pca_bounds_upper[i]:.3f}]")

    # --- Проверка обратного преобразования ---
    X_check_scaled = pca.inverse_transform(X_pca)
    X_check        = weighted_mean + weighted_std * X_check_scaled
    if use_log_scale:
        X_check[:, 2] = 10**X_check[:, 2]
        X_check[:, 3] = 10**X_check[:, 3]

    _write("\nПроверка обратного преобразования:")
    param_names = ['Q', 'gh', 'rh', 'rho0']
    for i, name in enumerate(param_names):
        _write(f"  {name:5s}: [{X_check[:, i].min():.4f}, "
               f"{X_check[:, i].max():.4f}]")

    # --- Сохранение модели ---
    scaler     = WeightedScaler(weighted_mean, weighted_std)
    model_data = {
        'scaler':           scaler,
        'pca':              pca,
        'X_good':           X_transformed,
        'X_raw':            X_raw,
        'use_log_scale':    use_log_scale,
        'pca_bounds_lower': pca_bounds_lower,
        'pca_bounds_upper': pca_bounds_upper,
        'data_good':        data_good,
        'weights':          weights,
    }
    # PCA-модель НЕ сохраняется на диск: она не читается ни при восстановлении
    # из checkpoint (там X_obs/Y_obs/turbo), ни параллельными процессами (те
    # читают историю out_*.txt). model_data используется только в памяти.
    _write("\nPCA-модель построена (в памяти, без сохранения на диск)")


    # --- Уведомление о bootstrap ---
    if bootstrap_results:
        if nearest_incl_used is not None:
            _src_txt = (f"incl={incl:.2f}° (из {nearest_incl_used:.2f}°, "
                        f"dist={dist_used:.1f}°)\n")
        else:
            _src_txt = f"incl={incl:.2f}°\n"
        send_notification(
            f"PCA-модель построена на bootstrap\n"
            f"{_src_txt}"
            f"Точек: {len(data_good)}, "
            f"n_components={n_comp_actual}",
            title=f"Galaxy {hostname_proc}: PCA готова",
            priority='default',
            tags=['white_check_mark']
        )

    # ==============================================================
    # ШАГ 3: ИНИЦИАЛИЗАЦИЯ GP И TuRBO
    # ==============================================================
    Y_pca  = -data_good[:, 6:7]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype  = torch.double

    X_obs = torch.tensor(X_pca,  dtype=dtype, device=device)
    Y_obs = torch.tensor(Y_pca,  dtype=dtype, device=device)

    _write(f"\nИсторических точек для GP: {len(X_obs)}")
    _write(f"Y (target): min={Y_obs.min().item():.4f}, "
           f"max={Y_obs.max().item():.4f}")

    prior_penalty_threshold = 10.0
    prior_min_points = MIN_POINTS_FOR_PCA
    prior_good_count = int(numpy.sum(data[:, 6] < prior_penalty_threshold))
    prior_needed_count = max(0, prior_min_points - prior_good_count)
    prior_history_sufficient = prior_needed_count == 0
    prior_candidates = []
    if Q1:
        _write("[Q1 init] Начальные точки уже обработаны до PCA; повторного prior-набора нет.")
    else:
        _write(f"Точек out_-истории с penalty < {prior_penalty_threshold:g}: "
               f"{prior_good_count}/{prior_min_points}; "
               f"добрать извне: {prior_needed_count}")

    turbo = TuRBO_PCA_Fixed(
        model_data      = model_data,
        output_file     = output_file,
        bounds_original = bounds_original,
        noise_var       = 0.017**2,
        batch_size      = 1,
        length_init     = length_init,
        success_tol     = 3,
        n_candidates    = 5000,
        device          = device,
        dtype           = dtype,
    )

    # ==============================================================
    # ШАГ 4: CHECKPOINT / RESUME
    # ==============================================================
    checkpoint_file = f"checkpoint_{hostname_proc}.pkl"
    start_iter      = 1
    do_prior        = True
    state           = {}

    if resume and not _resume_initial and os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'rb') as f:
                state = pickle.load(f)

            saved_coords = (q1_checkpoint_coords(state, model_data)
                            if Q1 or 'params_obs' in state else state['X_obs'])
            X_obs = torch.tensor(saved_coords, dtype=dtype, device=device)
            Y_obs = torch.tensor(state['Y_obs'], dtype=dtype, device=device)

            turbo.length        = state['turbo_length']
            turbo.success_count = state['turbo_success']
            turbo.failure_count = state['turbo_failure']

            number_of_h_IC_lw    = state.get('n_h_IC_lw',    0)
            number_of_find_w_U   = state.get('n_find_w_U',   0)
            best_overall_target  = state.get('best_target',  -float('inf'))
            best_overall_Upsilon = state.get('best_Upsilon',  None)

            start_iter = state['iteration'] + 1
            do_prior   = False

            msg  = f"\n{'='*60}\n"
            msg += f"ВОЗОБНОВЛЕНИЕ С CHECKPOINT на {hostname_proc}\n"
            msg += f"{'='*60}\n"
            msg += f"  Файл:            {checkpoint_file}\n"
            msg += f"  Сохранён:        {state.get('timestamp','?')}\n"
            msg += f"  Итерация старта: {start_iter}/{n_iter}\n"
            msg += f"  Точек в истории: {len(X_obs)}\n"
            msg += f"  Лучший target:   {Y_obs.max().item():.6f}\n"
            msg += f"  TR length:       {turbo.length:.4f}\n"
            msg += f"  Вычислений halo: {number_of_h_IC_lw}\n"
            msg += f"{'='*60}"
            _write(msg)

            send_notification(
                f"Возобновление на {hostname_proc}\n"
                f"Итерация {start_iter}/{n_iter}\n"
                f"Лучший target: {Y_obs.max().item():.6f}",
                title=f"Galaxy {hostname_proc}: restart",
                priority='high',
                tags=['rocket']
            )

        except Exception as e:
            if globals().get('orblib_store') is not None:
                raise
            state = {}
            msg = (f"ПРЕДУПРЕЖДЕНИЕ: checkpoint повреждён ({e}),\n"
                   f"  стартуем с нуля")
            _write("# " + msg)
            start_iter = 1
            do_prior   = True
    else:
        _write("# Checkpoint не найден, запуск с нуля")

    completed_iteration = start_iter - 1
    turbo.params_obs = (state['params_obs'] if resume and not _resume_initial
                        and os.path.exists(checkpoint_file) and 'params_obs' in state else
                        [dict(zip(('Q', 'gh', 'rh', 'rho0'), map(float, row[1:5]))) for row in data_good])
    checkpoint_for_stop = lambda: save_checkpoint(X_obs, Y_obs, turbo, completed_iteration, sync=False)
    if globals().get('orblib_store') is not None:
        check_storage_stop()
    if Q1:
        do_prior = False

    if do_prior and prior_history_sufficient:
        _write("Prior не требуется: в out_-истории достаточно точек "
               f"с penalty < {prior_penalty_threshold:g}")
        do_prior = False

    if do_prior:
        # Внешние penalty используются только для порядка кандидатов.
        # Орбиты и penalty выбранной prior-точки всегда пересчитываются.
        prior_groups = []
        nearest_data, nearest_incl, nearest_dist = find_nearest_incl_data(
            storage_patterns, host_patterns, incl)
        if nearest_data is not None:
            nearest_data = nearest_data[numpy.argsort(nearest_data[:, 6])][:10]
            prior_groups.append(('nearest-out', nearest_incl, nearest_data))
            _write(f"Prior source nearest-out: incl={nearest_incl:.2f}, "
                   f"dist={nearest_dist:.2f}, кандидатов={len(nearest_data)}")
        else:
            _write("Prior source nearest-out: кандидатов нет")

        canonical_data, canonical_incl, canonical_files = \
            load_prior_candidates_from_patterns(
                prior_patterns, incl, nearest_fallback=True,
                sync_from_yadisk=True)
        if canonical_data is not None:
            canonical_data = canonical_data[
                numpy.argsort(canonical_data[:, 6])][:10]
            prior_groups.append(('canonical-4Ups', canonical_incl,
                                 canonical_data))
            _write(f"Prior source canonical-4Ups: файлов={canonical_files}, "
                   f"incl={canonical_incl:.2f}, "
                   f"кандидатов={len(canonical_data)}")
        else:
            _write(f"Prior source canonical-4Ups: кандидатов нет "
                   f"(файлов={canonical_files})")

        if seed_from_pa468 and seed_patterns:
            pa_data, pa_incl, pa_files = load_prior_candidates_from_patterns(
                seed_patterns, incl, nearest_fallback=False,
                sync_from_yadisk=True)
            if pa_data is not None:
                pa_data = pa_data[numpy.argsort(pa_data[:, 6])][:10]
                prior_groups.append(('PA46.8', pa_incl, pa_data))
                _write(f"Prior source PA46.8: файлов={pa_files}, "
                       f"incl={pa_incl:.2f}, кандидатов={len(pa_data)}")
            else:
                _write(f"Prior source PA46.8: кандидатов нет "
                       f"(файлов={pa_files})")

        prior_seen = set()
        for rank in range(10):
            for source, source_incl, source_data in prior_groups:
                if rank >= len(source_data):
                    continue
                row = source_data[rank]
                key = tuple(f"{value:.6g}" for value in row[1:5])
                if key in prior_seen:
                    continue
                prior_seen.add(key)
                prior_candidates.append({
                    'row': row,
                    'source': source,
                    'source_incl': source_incl,
                })
        prior_candidates = prior_candidates[:prior_needed_count]
        _write(f"Prior pool: {len(prior_candidates)}/{prior_needed_count} "
               f"кандидатов для добора из {len(prior_groups)} "
               "внешних источников")
        if not prior_candidates:
            _write("Prior пропущен: внешние кандидаты не найдены")
            do_prior = False

    # ==============================================================
    # ШАГ 5: АПРИОРНАЯ ТОЧКА
    # ==============================================================
    if do_prior:
        _write("\nДобавление априорной точки (первая свободная из prior pool):")
        prior_added = False
        for prior_rank, candidate in enumerate(prior_candidates, start=1):
            best_historical = candidate['row']
            prior_params = {
                'Q':    best_historical[1],
                'gh':   best_historical[2],
                'rh':   best_historical[3],
                'rho0': best_historical[4],
            }
            prior_pc = params_to_pca_fixed(prior_params, model_data)
            prior_eval_params = pca_to_params_fixed(
                prior_pc, model_data, bounds_original)
            resv_fp, skip = _try_reserve_candidate(
                prior_eval_params, resv_dir, reserve_eps,
                reserve_ttl_sec, bounds_original)
            if skip:
                _write(f"  [prior] #{prior_rank} ({candidate['source']}) "
                       "занята → следующая")
                continue

            _write(f"  [prior] выбрана #{prior_rank} "
                   f"source={candidate['source']} "
                   f"source_incl={candidate['source_incl']:.2f}: "
                   f"Q={prior_eval_params['Q']:.4f}, "
                   f"gh={prior_eval_params['gh']:.4f}, "
                   f"rh={prior_eval_params['rh']:.4f}, "
                   f"rho0={prior_eval_params['rho0']:.4f}")
            _write(f"  PCA-координаты априорной точки: {prior_pc}")
            _write("  Вычисление penalty для априорной точки...")
            prior_completed = False
            try:
                prior_y = halo_IC_lib_weights_pca_fixed(
                    prior_pc, model_data, bounds_original,
                    densityStars, datasets, alphah, betah,
                    allow_orblib_reuse=False,
                )
                prior_completed = True
                if resv_fp:
                    try:
                        os.utime(resv_fp, None)
                    except OSError:
                        pass
            except OrblibBusyError:
                _write(f"  [prior] orblib #{prior_rank} строится → следующая")
                continue
            finally:
                if not prior_completed:
                    release_reservation(resv_fp)

            X_obs = torch.cat([
                X_obs,
                torch.tensor([prior_pc], dtype=dtype, device=device)
            ], dim=0)
            Y_obs = torch.cat([
                Y_obs,
                torch.tensor([[prior_y]], dtype=dtype, device=device)
            ], dim=0)
            _write(f"  Априорная точка добавлена. Penalty={-prior_y:.6f}")
            prior_added = True
            turbo.params_obs.append(prior_eval_params.copy())
            if globals().get('orblib_store') is not None:
                checkpoint_for_stop()
                check_storage_stop()
        if not prior_added:
            _write("  [prior] весь prior pool занят — переходим к TuRBO без ожидания")

    # ==============================================================
    # ШАГ 6: ОСНОВНОЙ ЦИКЛ TuRBO
    # ==============================================================
    _write("\n" + "=" * 60)
    _write(f"ЗАПУСК TuRBO-PCA: {n_iter} итераций")
    _write("=" * 60)

    y_best_prev = Y_obs.max().item()
    y_last      = Y_obs.max().item()

    new_points_params  = []   # буфер параметров текущего запуска
    new_points_penalty = []   # буфер penalty текущего запуска

    for iteration in range(start_iter, n_iter + 1):
        if globals().get('orblib_store') is not None:
            check_storage_stop()

        # --- Заголовок итерации ---
        y_last_source = (
            "из предыдущей итерации"
            if iteration > start_iter
            else "лучшее из истории"
        )
        _write(f"\n--- Итерация {iteration}/{n_iter} на {hostname_proc} ---")
        _write(f"    Лучший target     = {Y_obs.max().item():.6f}")
        _write(f"    Предыдущий target = {y_last:.6f}  ({y_last_source})")
        _write(f"    Размер TR         = {turbo.length:.4f}")

        # --- Предложение и атомарное резервирование новой точки ---
        candidate_done = False
        local_pending = []
        for claim_attempt in range(max(1, reserve_max_retries + 1)):
            active_resv = (read_active_reservations(
                               resv_dir, reserve_ttl_sec,
                               exclude_suffix=hostname_proc)
                           if reserve_points else [])
            pend = []
            for r in active_resv:
                try:
                    pend.append(params_to_pca_fixed(r['params'], model_data))
                except Exception:
                    pass
            pend.extend(local_pending)
            X_pending = (torch.tensor(numpy.array(pend), dtype=dtype,
                                      device=device)
                         if pend else None)

            X_next = turbo.suggest(X_obs, Y_obs, X_pending=X_pending)
            pc_coords = X_next[0].cpu().numpy()
            new_params_i = pca_to_params_fixed(
                pc_coords, model_data, bounds_original)

            jitter_attempt = 0
            while (jitter_attempt < reserve_max_retries
                   and any(reservation_dist_norm(new_params_i, r['params'],
                                                  bounds_original) < reserve_eps
                           for r in active_resv)):
                jitter_attempt += 1
                pc_coords = pc_coords + proc_rng.normal(
                    scale=0.1 * turbo.length, size=pc_coords.shape)
                new_params_i = pca_to_params_fixed(
                    pc_coords, model_data, bounds_original)
            if jitter_attempt:
                X_next = torch.tensor([pc_coords], dtype=dtype, device=device)
                _write(f"    [reserve] кандидат сдвинут за "
                       f"{jitter_attempt} попыток")

            resv_fp, skip = _try_reserve_candidate(
                new_params_i, resv_dir, reserve_eps,
                reserve_ttl_sec, bounds_original)
            if skip:
                _write(f"    [reserve] busy → resuggest "
                       f"({claim_attempt + 1}/{reserve_max_retries + 1})")
                local_pending.append(pc_coords.copy())
                continue

            try:
                y_next = halo_IC_lib_weights_pca_fixed(
                    pc_coords, model_data, bounds_original,
                    densityStars, datasets, alphah, betah
                )
            except OrblibBusyError:
                _write(f"    [orblib] build busy → resuggest "
                       f"({claim_attempt + 1}/{reserve_max_retries + 1})")
                local_pending.append(pc_coords.copy())
                continue
            finally:
                release_reservation(resv_fp)
            candidate_done = True
            break

        if not candidate_done:
            _write("    [reserve] свободный кандидат не найден — "
                   "итерация пропущена без ожидания")
            continue

        # --- Сохраняем в буфер ---
        new_points_params.append(new_params_i)
        new_points_penalty.append(-y_next)   # penalty = -y_next

        # --- Обновление TuRBO и истории ---
        Y_next      = torch.tensor([[y_next]], dtype=dtype, device=device)
        turbo._update_tr(y_next, y_best_prev)
        y_best_prev = max(y_best_prev, y_next)
        X_obs       = torch.cat([X_obs, X_next],  dim=0)
        Y_obs       = torch.cat([Y_obs, Y_next],  dim=0)
        y_last      = y_next
        completed_iteration = iteration
        turbo.params_obs.append(new_params_i.copy())
        if globals().get('orblib_store') is not None:
            checkpoint_for_stop()
            check_storage_stop()

        # --- Перезапуск TR если схлопнулась ---
        if turbo.length < turbo.length_min:
            _write("  [TuRBO-PCA] TR схлопнулась — перезапуск")
            turbo.length        = length_init
            turbo.success_count = 0
            turbo.failure_count = 0

        # --- Периодическое обновление PCA ---
        if (pca_update_interval is not None
                and iteration % pca_update_interval == 0
                and len(new_points_params) >= 5):

            _write(f"\n  [PCA] Обновление PCA на итерации {iteration}...")

            model_data, X_obs, Y_obs, turbo = _update_pca_model(
                model_data        = model_data,
                data_good         = data_good,
                new_params        = new_points_params,
                new_penalties     = new_points_penalty,
                bounds_original   = bounds_original,
                use_log_scale     = use_log_scale,
                expand_pca_bounds = expand_pca_bounds,
                X_obs             = X_obs,
                Y_obs             = Y_obs,
                turbo             = turbo,
                output_file       = output_file,
                dtype             = dtype,
                device            = device,
                # Параметры для чтения параллельных файлов:
                storage_patterns  = storage_patterns,
                host_patterns     = host_patterns,
                incl_filter       = incl,
                read_parallel     = True,
                current_suffix    = hostname_proc,
                penalty_cutoff    = cutoff_start,
                target_fraction   = target_fraction,
                min_points        = 10,
            )

            _write(f"  [PCA] Обновление завершено. "
                   f"Точек в буфере: {len(new_points_params)}")

        # --- Checkpoint и уведомления ---
        if iteration % 3 == 0 or iteration == n_iter:
            save_checkpoint(X_obs, Y_obs, turbo, iteration)
            send_notification(
                f"Итерация {iteration}/{n_iter} на {hostname_proc}\n"
                f"incl={incl:.2f}\n"
                f"Лучший penalty:  {-Y_obs.max().item():.4f}\n"
                f"Текущий penalty: {-y_next:.4f}\n"
                f"TR length: {turbo.length:.4f}",
                title=f"Galaxy {hostname_proc}: Прогресс",
                priority='min',
                tags=['chart_with_upwards_trend']
            )

    # ==============================================================
    # ШАГ 7: РЕЗУЛЬТАТ
    # ==============================================================
    best_idx    = Y_obs.argmax().item()
    best_pc     = X_obs[best_idx].cpu().numpy()
    best_target = Y_obs[best_idx].item()
    best_params = pca_to_params_fixed(best_pc, model_data, bounds_original)

    _write("\n" + "=" * 60)
    _write("РЕЗУЛЬТАТ TuRBO-PCA:")
    _write("=" * 60)

    for line in [
        f"  PC-координаты: {best_pc}",
        f"  incl    = {incl:.2f}",
        f"  Q       = {best_params['Q']:.6f}",
        f"  gh      = {best_params['gh']:.6f}",
        f"  rh      = {best_params['rh']:.6f}",
        f"  rho0    = {best_params['rho0']:.6f}",
        f"  Upsilon = {best_overall_Upsilon:.6f}",
        f"  penalty = {-best_target:.6f}",
        f"\nВсего вычислений целевой функции: {number_of_h_IC_lw}",
        f"Всего оптимизаций Upsilon: {number_of_find_w_U}",
        "=" * 60,
    ]:
        _write(line)

    _write(f"# End: {datetime.datetime.now()}")

    if globals().get('orblib_store') is not None:
        checkpoint_for_stop()
        with open(f'checkpoint_{hostname_proc}.pkl', 'rb') as stream:
            checksum = hashlib.file_digest(stream, 'md5').hexdigest()
        atomic_bytes(orblib_store.control / f'complete_{hostname_proc}', checksum.encode())
    return best_params, best_overall_Upsilon, -best_target

def compare_good_vs_acceptable(data, cutoff1=0.60, cutoff2=0.75,
                                incl_filter=None, diag_file=None):
    """
    Сравнение хороших и приемлемых точек.
    incl_filter: если не None — фильтровать по наклонению (столбец 0)
    diag_file:   если не None — дублировать вывод в файл
    """
    # --- Фильтр по наклонению ---
    if incl_filter is not None:
        mask = numpy.abs(data[:, 0] - incl_filter) < 0.01
        data = data[mask]
        incl_msg = f" (incl={incl_filter})"
    else:
        incl_msg = " (все наклонения)"

    good       = data[data[:, 6] <= cutoff1]
    acceptable = data[(data[:, 6] > cutoff1) & (data[:, 6] <= cutoff2)]

    lines = []
    lines.append(f"\nСравнение хороших и приемлемых точек{incl_msg}:")
    lines.append(f"  Хороших     (≤{cutoff1}):          {len(good)}")
    lines.append(f"  Приемлемых  ({cutoff1}–{cutoff2}): {len(acceptable)}")

    if len(good) == 0:
        lines.append("  ВНИМАНИЕ: нет хороших точек для сравнения.")
        for line in lines:
            print(line)
        if diag_file:
            with open(diag_file, 'a') as f:
                f.write('\n'.join(lines) + '\n')
        return

    lines.append(f"\n  {'Параметр':10s} {'Хорошие':>12s} {'Приемлемые':>12s} {'Разница':>12s}")
    lines.append(f"  {'-'*48}")

    names = ['Q', 'gh', 'rh', 'rho0', 'Upsilon']
    for i, name in enumerate(names):
        m1 = good[:, i + 1].mean()
        if len(acceptable) > 0:
            m2       = acceptable[:, i + 1].mean()
            diff_str = f"{abs(m1 - m2):12.4f}"
            m2_str   = f"{m2:12.4f}"
        else:
            m2_str   = f"{'—':>12s}"
            diff_str = f"{'—':>12s}"
        lines.append(f"  {name:10s} {m1:12.4f} {m2_str} {diff_str}")

    for line in lines:
        print(line)
    if diag_file:
        with open(diag_file, 'a') as f:
            f.write('\n'.join(lines) + '\n')


# ==============================================================
#  ДИАГНОСТИКА: Сравнение PCA-пространств
# ==============================================================
def diagnose_pca_space(storage_patterns, host_patterns,
                       cutoff_start=0.60, incl_filter=None):
    """
    storage_patterns: паттерны для поиска в хранилище (все серверы)
    host_patterns:    паттерны файлов своего сервера
    cutoff_start:     порог отсечки по penalty
    incl_filter:      если не None — фильтровать данные по наклонению.
                      Если None — используется глобальная переменная incl.
    """
    # --- Имя файла диагностики ---
    diag_file = f"diagnose_pca_space_{hostname_proc}.txt"

    # --- Фильтр по наклонению ---
    if incl_filter is None:
        incl_filter = incl          # глобальная переменная
    incl_msg = f"incl={incl_filter}"

    def _write(text):
        """Вспомогательная функция: печать + запись в файл."""
        print(text)
        with open(diag_file, 'a') as f:
            f.write(text + '\n')

    _write("\n" + "=" * 70)
    _write(f"ДИАГНОСТИКА PCA-ПРОСТРАНСТВА  ({incl_msg})")
    _write(f"Файл диагностики: {diag_file}")
    _write("=" * 70)

    # --- Загрузка данных ---
   # --- Загрузка данных через load_fresh_data_from_files ---
    # Читаем ВСЕ файлы включая свой (exclude_suffix=None),
    # так как диагностика должна видеть полную картину
    _write("\nЗагрузка данных...")
    data, file_counts = load_fresh_data_from_files(
        storage_patterns = storage_patterns,
        host_patterns    = host_patterns,
        incl_filter      = incl_filter,
        use_log_scale    = False,      # сырые данные, без логарифмирования
        exclude_suffix   = None,       # читаем все файлы включая свой
        return_full      = True,       # нужен полный массив
    )

    # --- Отчёт по файлам ---
    _write(f"\nПрочитано файлов: {len(file_counts)}")
    for fname, cnt in file_counts.items():
        _write(f"  {fname}: {cnt} строк")

    if data is None or len(data) == 0:
        _write("Нет данных для диагностики.")
        return None

    _write(f"Загружено строк (incl={incl_filter}): {len(data)}")

    # --- Выбор cutoff ---
    penalty_cutoff = cutoff_start
    mask_good      = data[:, 6] <= penalty_cutoff
    data_good      = data[mask_good]

    if len(data_good) == 0:
        _write(f"\nВНИМАНИЕ: Нет точек с penalty <= {penalty_cutoff}.")
        adaptive_cutoff = numpy.percentile(data[:, 6], 30)
        _write(f"Используем адаптивный cutoff (лучшие 30%): {adaptive_cutoff:.4f}")
        penalty_cutoff = adaptive_cutoff
        mask_good      = data[:, 6] <= penalty_cutoff
        data_good      = data[mask_good]

        if len(data_good) == 0:
            _write("Ошибка: не удалось отобрать точки. Пропускаем диагностику.")
            return None

    _write(f"\nВсего точек ({incl_msg}):              {len(data)}")
    _write(f"Точек с penalty <= {penalty_cutoff:.4f}: {len(data_good)}")

    # --- Распределение параметров ---
    _write("\nРаспределение параметров (хорошие точки):")
    _write("-" * 50)
    param_names = ['Q', 'gh', 'rh', 'rho0', 'Upsilon']
    for i, name in enumerate(param_names):
        vals = data_good[:, i + 1]
        _write(f"  {name:8s}: min={vals.min():8.3f}, max={vals.max():8.3f}, "
               f"mean={vals.mean():8.3f}, std={vals.std():8.3f}")

    # --- Корреляционная матрица ---
    _write("\nКорреляционная матрица:")
    _write("-" * 50)
    X    = data_good[:, 1:6]
    corr = numpy.corrcoef(X.T)
    _write("        Q      gh      rh    rho0     Ups")
    for i, name in enumerate(param_names):
        row_str = f"{name:5s} " + "".join(f"{corr[i,j]:7.3f} " for j in range(5))
        _write(row_str)

    # --- PCA без Upsilon ---
    _write("\nСравнение PCA с Upsilon и без:")
    _write("-" * 50)

    X_with_ups = data_good[:, 1:6]
    scaler1    = StandardScaler()
    pca1       = PCA(n_components=min(4, len(data_good)) if Q1 else 4)
    pca1.fit(scaler1.fit_transform(X_with_ups))
    _write(f"С Upsilon:\n"
           f"  Explained variance: {pca1.explained_variance_ratio_}\n"
           f"  Cumulative:         {numpy.cumsum(pca1.explained_variance_ratio_)}")

    X_no_ups = data_good[:, 1:5]
    scaler2  = StandardScaler()
    pca2     = PCA(n_components=min(3, len(data_good)) if Q1 else 4)
    pca2.fit(scaler2.fit_transform(X_no_ups))
    _write(f"\nБез Upsilon:\n"
           f"  Explained variance: {pca2.explained_variance_ratio_}\n"
           f"  Cumulative:         {numpy.cumsum(pca2.explained_variance_ratio_)}")

    # --- PCA с логарифмическим масштабированием ---
    _write("\nС логарифмическим масштабированием:")
    X_log       = X_no_ups.copy()
    X_log[:, 2] = numpy.log10(X_no_ups[:, 2])
    X_log[:, 3] = numpy.log10(X_no_ups[:, 3])
    scaler3     = StandardScaler()
    pca3        = PCA(n_components=min(3, len(data_good)) if Q1 else 4)
    pca3.fit(scaler3.fit_transform(X_log))
    _write(f"  Explained variance: {pca3.explained_variance_ratio_}\n"
           f"  Cumulative:         {numpy.cumsum(pca3.explained_variance_ratio_)}")

    # --- Проверка обратного преобразования ---
    _write("\nПроверка обратного преобразования:")
    _write("-" * 50)
    idx        = numpy.argmin(data_good[:, 6])
    best_point = data_good[idx]
    _write(f"Лучшая точка из данных:\n"
           f"  Q={best_point[1]:.4f}, gh={best_point[2]:.4f}, "
           f"rh={best_point[3]:.4f}, rho0={best_point[4]:.4f}, "
           f"Ups={best_point[5]:.4f}, pen={best_point[6]:.4f}")

    params     = {'Q': best_point[1], 'gh': best_point[2],
                  'rh': best_point[3], 'rho0': best_point[4]}
    X_test     = numpy.array([[params['Q'], params['gh'],
                               numpy.log10(params['rh']),
                               numpy.log10(params['rho0'])]])
    X_t_scaled = scaler3.transform(X_test)
    pc_coords  = pca3.transform(X_t_scaled)
    _write(f"\nPCA-координаты: {pc_coords[0]}")

    X_back_scaled = pca3.inverse_transform(pc_coords)
    X_back        = scaler3.inverse_transform(X_back_scaled)
    _write(f"Обратное преобразование:\n"
           f"  Q={X_back[0,0]:.4f}, gh={X_back[0,1]:.4f}, "
           f"rh={10**X_back[0,2]:.4f}, rho0={10**X_back[0,3]:.4f}")
    _write(f"\nОшибка обратного преобразования:\n"
           f"  Q:    {abs(X_back[0,0] - params['Q']):.6f}\n"
           f"  gh:   {abs(X_back[0,1] - params['gh']):.6f}\n"
           f"  rh:   {abs(10**X_back[0,2] - params['rh']):.6f}\n"
           f"  rho0: {abs(10**X_back[0,3] - params['rho0']):.6f}")

    # --- Статистика по cutoff ---
    _write("\nКоличество точек по порогам penalty:")
    cutoffs = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
               1.0,  1.5,  2.0,  3.0]
    for cutoff in cutoffs:
        n_pts = numpy.sum(data[:, 6] <= cutoff)
        _write(f"  penalty <= {cutoff:.2f}: "
               f"{n_pts:5d} точек ({100 * n_pts / len(data):.1f}%)")

    # --- Сравнение хороших и приемлемых ---
    compare_good_vs_acceptable(
        data,
        cutoff1=cutoff_start,
        cutoff2=min(cutoff_start * 1.25, cutoff_start + 0.15),
        incl_filter=incl_filter,
        diag_file=diag_file
    )

    sync_to_yadisk()

    return data_good

# ==============================================================
#  ЗАПУСК
# ==============================================================


# print("Запуск диагностики...")
# diagnose_pca_space(files, cutoff_start=cutoff_start)

# best_params, best_Upsilon, best_penalty = run_pca_optimization(
#             files=files,
#             cutoff_start=cutoff_start,
#             n_components=3,
#             n_iter=40,
#             length_init=0.6,
#             use_log_scale=True,resume= False
#         ) 

# ============================================================
# ЗАПУСК (в самом конце скрипта)
# ============================================================
if __name__ == '__main__':
    
    send_notification(
    f"Старт расчёта на {hostname_proc}\nincl={incl}\nresume={do_resume}",
    title=f"Galaxy {hostname_proc}: Старт",
    priority='high',
    tags=['rocket']
    )
    
    # Watchdog в фоне (опционально)
    # subprocess.Popen(['bash', 'watchdog.sh'])
    
    try:
        # Диагностика: читает все файлы через load_fresh_data_from_files
        diagnose_pca_space(
            storage_patterns = storage_patterns,
            host_patterns    = host_patterns,
            cutoff_start     = cutoff_start,
            incl_filter      = incl,
        )
        
        best_params, best_Upsilon, best_penalty = run_pca_optimization(
            storage_patterns = storage_patterns,
            host_patterns    = host_patterns,
            cutoff_start     = cutoff_start,
            n_components     = 3,
            n_iter           = 40,
            length_init      = 0.6,
            use_log_scale    = True,
            resume           = do_resume,
            pca_update_interval = 6,
            seed_patterns    = seed_patterns,
            prior_patterns   = prior_seed_patterns,
            seed_from_pa468  = args.seed_from_pa468,
        )
        
        check_storage_stop()
        finalize(best_params, best_Upsilon, best_penalty)

    except StorageStop as error:
        checkpoint_for_stop()
        print(f'Расчёт остановлен, локальный checkpoint сохранён: {error.reason}', flush=True)
        raise SystemExit(75)
        
    except Exception as e:
        # При любой ошибке — сохранить что есть и уведомить
        send_notification(
            f"ОШИБКА на {hostname_proc}:\n{str(e)[:300]}",
            title=f"Galaxy {hostname_proc}: ОШИБКА",
            priority='urgent',    # срочное, со звуком
            tags=['warning', 'rotating_light']
            )
        print(f"Критическая ошибка: {e}")
        
        # Попытка сохранить хоть что-то
        sync_to_yadisk(remote_dir='galaxy_results_emergency')
        
        # Выключение через 2 минуты
        #subprocess.Popen(['sudo', 'shutdown', '-h', '+2'])
        raise