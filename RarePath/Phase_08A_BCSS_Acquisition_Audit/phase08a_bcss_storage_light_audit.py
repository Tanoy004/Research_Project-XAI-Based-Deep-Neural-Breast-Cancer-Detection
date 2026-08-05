# RarePath Phase 08A — BCSS Storage-Light Acquisition and Integrity Audit
# Downloads BCSS to Colab temporary storage, not Google Drive.

from google.colab import drive

drive.mount('/content/drive')

import gc
import json
import os
import re
import shutil
import warnings
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from PIL import Image, ImageFile
from tqdm.auto import tqdm

warnings.filterwarnings('ignore')
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -----------------------------------------------------------------------------
# Paths and configuration
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path('/content/drive/MyDrive/RarePath_BreakHis_Project')
PHASE_ROOT = PROJECT_ROOT / 'Phase_08A_BCSS_Storage_Light_Audit'
TEMP_CACHE = Path('/content/bcss_hf_cache')

DIRS = {
    'metadata': PHASE_ROOT / 'metadata',
    'reports': PHASE_ROOT / 'reports',
    'figures': PHASE_ROOT / 'figures',
    'montages': PHASE_ROOT / 'figures' / 'montages',
    'qc': PHASE_ROOT / 'figures' / 'qc',
}
for folder in DIRS.values():
    folder.mkdir(parents=True, exist_ok=True)
TEMP_CACHE.mkdir(parents=True, exist_ok=True)

SEED = 2026
EXPECTED_ROWS = 151
EXPECTED_LABEL_MIN = 0
EXPECTED_LABEL_MAX = 21
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

HF_CANDIDATES = [
    'MedOtter/BCSS',
    'Angelou0516/BCSS',
    'OctoMed/BCSS',
    'nabil-m/bcss',
]

LABEL_MAP = {
    0: 'outside_roi',
    1: 'tumor',
    2: 'stroma',
    3: 'lymphocytic_infiltrate',
    4: 'necrosis_or_debris',
    5: 'glandular_secretions',
    6: 'blood',
    7: 'exclude',
    8: 'metaplasia_NOS',
    9: 'fat',
    10: 'plasma_cells',
    11: 'other_immune_infiltrate',
    12: 'mucoid_material',
    13: 'normal_acinus_or_duct',
    14: 'lymphatics',
    15: 'undetermined',
    16: 'nerve',
    17: 'skin_adnexa',
    18: 'blood_vessel',
    19: 'angioinvasion',
    20: 'dcis',
    21: 'other',
}

# Study-specific five-class reduction aligned with the five-class task in the
# original BCSS paper. The original 22-class masks are never overwritten.
COARSE5_MAP = {
    1: 'tumor',
    19: 'tumor',
    20: 'tumor',
    2: 'stroma',
    3: 'inflammatory',
    10: 'inflammatory',
    11: 'inflammatory',
    4: 'necrosis',
    5: 'other',
    6: 'other',
    8: 'other',
    9: 'other',
    12: 'other',
    13: 'other',
    14: 'other',
    16: 'other',
    17: 'other',
    18: 'other',
    21: 'other',
}
IGNORE_LABELS = {0, 7, 15}
COARSE5_CLASSES = ['tumor', 'stroma', 'inflammatory', 'necrosis', 'other']

print('Phase output:', PHASE_ROOT)
print('Temporary BCSS cache:', TEMP_CACHE)
print('Drive receives reports only; raw BCSS stays in /content.')

# -----------------------------------------------------------------------------
# Temporary-disk check
# -----------------------------------------------------------------------------

runtime_usage = shutil.disk_usage('/content')
drive_usage = shutil.disk_usage('/content/drive')
print('Colab temporary free space:', round(runtime_usage.free / 1024**3, 2), 'GB')
print('Drive free space:', round(drive_usage.free / 1024**3, 2), 'GB')

if runtime_usage.free / 1024**3 < 12:
    raise RuntimeError(
        'At least 12 GB of Colab temporary space is recommended. '
        'Use Runtime → Disconnect and delete runtime, reconnect, then rerun.'
    )

# -----------------------------------------------------------------------------
# Load BCSS from a public CC0 mirror
# -----------------------------------------------------------------------------

selected_source = None
dataset = None
load_errors = []

for candidate in HF_CANDIDATES:
    print('Trying:', candidate)
    try:
        dataset = load_dataset(
            candidate,
            split='train',
            cache_dir=str(TEMP_CACHE),
        )
        selected_source = candidate
        print('Loaded:', candidate)
        break
    except Exception as exc:
        load_errors.append({'source': candidate, 'error': repr(exc)})
        print('Failed:', repr(exc)[:500])

if dataset is None:
    pd.DataFrame(load_errors).to_csv(
        DIRS['reports'] / 'dataset_load_errors.csv',
        index=False,
    )
    raise RuntimeError('All BCSS mirror attempts failed. Upload dataset_load_errors.csv.')

print('Rows:', len(dataset))
print('Columns:', dataset.column_names)
print('Features:', dataset.features)

required_columns = {'image', 'mask'}
missing_columns = required_columns - set(dataset.column_names)
if missing_columns:
    raise KeyError(f'Missing required BCSS columns: {sorted(missing_columns)}')

# -----------------------------------------------------------------------------
# Robust metadata helpers
# -----------------------------------------------------------------------------

TCGA_PATTERN = re.compile(r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})', re.I)


def derive_patient_id(record, image_id):
    value = record.get('patient_id')
    if value is not None and str(value).strip() not in {'', 'None', 'nan'}:
        return str(value).strip().upper()
    match = TCGA_PATTERN.search(str(image_id))
    if match:
        return match.group(1).upper()
    raise ValueError(f'Could not derive patient ID from image_id={image_id}')


def get_image_id(record, index):
    for key in ['image_id', 'id', 'filename', 'file_name']:
        value = record.get(key)
        if value is not None and str(value).strip() not in {'', 'None', 'nan'}:
            return str(value)
    image_obj = record['image']
    filename = getattr(image_obj, 'filename', None)
    if filename:
        return Path(filename).stem
    return f'BCSS_{index:03d}'


def ensure_pil(value, mode=None):
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, np.ndarray):
        image = Image.fromarray(value)
    else:
        image = Image.open(value)
    return image.convert(mode) if mode else image

# -----------------------------------------------------------------------------
# Full 151-image integrity and pixel-distribution audit
# -----------------------------------------------------------------------------

image_rows = []
label_count_rows = []
coarse_count_rows = []
montage_records = []

for index in tqdm(range(len(dataset)), desc='Auditing BCSS image-mask pairs'):
    record = dataset[index]
    image_id = get_image_id(record, index)
    patient_id = derive_patient_id(record, image_id)

    image = ensure_pil(record['image'], 'RGB')
    mask = ensure_pil(record['mask'], 'L')

    image_array = np.asarray(image)
    mask_array = np.asarray(mask)

    image_height, image_width = image_array.shape[:2]
    mask_height, mask_width = mask_array.shape[:2]
    dimensions_match = (
        image_height == mask_height and image_width == mask_width
    )

    unique_labels = np.unique(mask_array).astype(int)
    invalid_labels = unique_labels[
        (unique_labels < EXPECTED_LABEL_MIN)
        | (unique_labels > EXPECTED_LABEL_MAX)
    ]

    counts = np.bincount(
        mask_array.reshape(-1).astype(np.int64),
        minlength=EXPECTED_LABEL_MAX + 1,
    )[:EXPECTED_LABEL_MAX + 1]
    total_pixels = int(mask_array.size)

    for label_code, count in enumerate(counts):
        label_count_rows.append({
            'image_id': image_id,
            'patient_id': patient_id,
            'label_code': label_code,
            'label_name': LABEL_MAP[label_code],
            'pixel_count': int(count),
            'pixel_fraction': float(count / total_pixels),
            'present': bool(count > 0),
        })

    coarse_counts = {name: 0 for name in COARSE5_CLASSES}
    ignored_pixels = 0
    for label_code, count in enumerate(counts):
        if label_code in IGNORE_LABELS:
            ignored_pixels += int(count)
        elif label_code in COARSE5_MAP:
            coarse_counts[COARSE5_MAP[label_code]] += int(count)

    valid_pixels = max(1, total_pixels - ignored_pixels)
    for class_name in COARSE5_CLASSES:
        coarse_count_rows.append({
            'image_id': image_id,
            'patient_id': patient_id,
            'coarse_class': class_name,
            'pixel_count': int(coarse_counts[class_name]),
            'valid_pixel_fraction': float(coarse_counts[class_name] / valid_pixels),
            'present': bool(coarse_counts[class_name] > 0),
        })

    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)

    image_rows.append({
        'row_index': index,
        'image_id': image_id,
        'patient_id': patient_id,
        'xmin': record.get('xmin'),
        'ymin': record.get('ymin'),
        'image_width': int(image_width),
        'image_height': int(image_height),
        'mask_width': int(mask_width),
        'mask_height': int(mask_height),
        'dimensions_match': bool(dimensions_match),
        'image_mode': image.mode,
        'mask_mode': mask.mode,
        'unique_label_count': int(len(unique_labels)),
        'min_label': int(unique_labels.min()),
        'max_label': int(unique_labels.max()),
        'invalid_labels': ','.join(map(str, invalid_labels.tolist())),
        'total_pixels': total_pixels,
        'ignored_pixel_fraction': float(ignored_pixels / total_pixels),
        'mean_brightness': float(gray.mean()),
        'mean_saturation': float(hsv[:, :, 1].mean()),
        'blur_laplacian': float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        'white_fraction': float((gray > 240).mean()),
    })

    if index in np.linspace(0, len(dataset) - 1, 12, dtype=int):
        montage_records.append({
            'image_id': image_id,
            'patient_id': patient_id,
            'image': image.copy(),
            'mask': mask.copy(),
        })

image_metadata = pd.DataFrame(image_rows)
label_counts = pd.DataFrame(label_count_rows)
coarse_counts = pd.DataFrame(coarse_count_rows)

print('Images audited:', len(image_metadata))
print('Unique patients:', image_metadata['patient_id'].nunique())
print('Dimension mismatches:', int((~image_metadata['dimensions_match']).sum()))
print('Images with invalid mask labels:', int((image_metadata['invalid_labels'] != '').sum()))

# -----------------------------------------------------------------------------
# Patient-aware multilabel split
# -----------------------------------------------------------------------------

presence_22 = (
    label_counts.pivot_table(
        index='patient_id',
        columns='label_code',
        values='present',
        aggfunc='max',
        fill_value=False,
    )
    .reindex(columns=list(range(1, 22)), fill_value=False)
    .astype(int)
)

# Remove labels that occur in fewer than two patients from the stratification
# objective. They remain present in the metadata and evaluation tables.
stratification_columns = [
    column for column in presence_22.columns
    if int(presence_22[column].sum()) >= 2
]
Y = presence_22[stratification_columns].to_numpy()
patient_ids = presence_22.index.to_numpy()

outer = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=VALIDATION_FRACTION + TEST_FRACTION,
    random_state=SEED,
)
train_indices, temporary_indices = next(outer.split(patient_ids, Y))

relative_test_fraction = TEST_FRACTION / (VALIDATION_FRACTION + TEST_FRACTION)
inner = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=relative_test_fraction,
    random_state=SEED + 1,
)
temporary_Y = Y[temporary_indices]
validation_relative, test_relative = next(
    inner.split(patient_ids[temporary_indices], temporary_Y)
)
validation_indices = temporary_indices[validation_relative]
test_indices = temporary_indices[test_relative]

split_map = {}
for index in train_indices:
    split_map[patient_ids[index]] = 'train'
for index in validation_indices:
    split_map[patient_ids[index]] = 'validation'
for index in test_indices:
    split_map[patient_ids[index]] = 'test'

image_metadata['split'] = image_metadata['patient_id'].map(split_map)
label_counts['split'] = label_counts['patient_id'].map(split_map)
coarse_counts['split'] = coarse_counts['patient_id'].map(split_map)

split_patient_sets = {
    split: set(
        image_metadata.loc[image_metadata['split'] == split, 'patient_id']
    )
    for split in ['train', 'validation', 'test']
}

patient_overlap = (
    len(split_patient_sets['train'] & split_patient_sets['validation'])
    + len(split_patient_sets['train'] & split_patient_sets['test'])
    + len(split_patient_sets['validation'] & split_patient_sets['test'])
)

split_summary = (
    image_metadata.groupby('split')
    .agg(
        images=('image_id', 'size'),
        patients=('patient_id', 'nunique'),
        median_width=('image_width', 'median'),
        median_height=('image_height', 'median'),
    )
    .reset_index()
)

coarse_split_balance = (
    coarse_counts.groupby(['split', 'coarse_class'])
    .agg(
        pixels=('pixel_count', 'sum'),
        patients_present=('present', 'sum'),
    )
    .reset_index()
)
coarse_split_balance['pixel_fraction_within_split'] = (
    coarse_split_balance['pixels']
    / coarse_split_balance.groupby('split')['pixels'].transform('sum')
)

display(split_summary)
display(coarse_split_balance)

# -----------------------------------------------------------------------------
# Integrity checks
# -----------------------------------------------------------------------------

integrity_checks = pd.DataFrame([
    {
        'check': 'Expected image-mask rows',
        'observed': int(len(image_metadata)),
        'expected': EXPECTED_ROWS,
        'pass': int(len(image_metadata)) == EXPECTED_ROWS,
    },
    {
        'check': 'Unique patient IDs',
        'observed': int(image_metadata['patient_id'].nunique()),
        'expected': EXPECTED_ROWS,
        'pass': int(image_metadata['patient_id'].nunique()) == EXPECTED_ROWS,
    },
    {
        'check': 'Image-mask dimension mismatches',
        'observed': int((~image_metadata['dimensions_match']).sum()),
        'expected': 0,
        'pass': int((~image_metadata['dimensions_match']).sum()) == 0,
    },
    {
        'check': 'Images with labels outside 0..21',
        'observed': int((image_metadata['invalid_labels'] != '').sum()),
        'expected': 0,
        'pass': int((image_metadata['invalid_labels'] != '').sum()) == 0,
    },
    {
        'check': 'Patient overlap across splits',
        'observed': int(patient_overlap),
        'expected': 0,
        'pass': int(patient_overlap) == 0,
    },
    {
        'check': 'Missing split assignment',
        'observed': int(image_metadata['split'].isna().sum()),
        'expected': 0,
        'pass': int(image_metadata['split'].isna().sum()) == 0,
    },
])

display(integrity_checks)

# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

label_totals = (
    label_counts.groupby(['label_code', 'label_name'])['pixel_count']
    .sum()
    .reset_index()
)
label_totals = label_totals[label_totals['pixel_count'] > 0]
label_totals['fraction'] = label_totals['pixel_count'] / label_totals['pixel_count'].sum()

plt.figure(figsize=(12, 7))
plt.bar(label_totals['label_name'], label_totals['fraction'])
plt.xticks(rotation=80, ha='right')
plt.ylabel('Fraction of all mask pixels')
plt.title('BCSS original 22-label pixel distribution')
plt.tight_layout()
plt.savefig(DIRS['qc'] / 'original_label_distribution.png', dpi=180, bbox_inches='tight')
plt.show()

coarse_totals = coarse_counts.groupby('coarse_class')['pixel_count'].sum().reindex(COARSE5_CLASSES)
plt.figure(figsize=(8, 5))
plt.bar(coarse_totals.index, coarse_totals.values / coarse_totals.sum())
plt.ylabel('Fraction of valid coarse-task pixels')
plt.title('BCSS study-specific five-class distribution')
plt.tight_layout()
plt.savefig(DIRS['qc'] / 'coarse5_distribution.png', dpi=180, bbox_inches='tight')
plt.show()

# Image-mask montage. The mask uses a categorical colormap only for visualization.
plt.figure(figsize=(16, 24))
for index, item in enumerate(montage_records):
    image = item['image']
    mask = np.asarray(item['mask'])
    plt.subplot(len(montage_records), 2, 2 * index + 1)
    plt.imshow(image)
    plt.axis('off')
    plt.title(f"{item['image_id']} | {item['patient_id']}")
    plt.subplot(len(montage_records), 2, 2 * index + 2)
    plt.imshow(mask, vmin=0, vmax=21, cmap='tab20')
    plt.axis('off')
    plt.title('Indexed BCSS mask')
plt.tight_layout()
plt.savefig(DIRS['montages'] / 'bcss_image_mask_montage.png', dpi=160, bbox_inches='tight')
plt.show()

# Split balance visualization.
pivot_balance = coarse_split_balance.pivot(
    index='coarse_class',
    columns='split',
    values='pixel_fraction_within_split',
).reindex(COARSE5_CLASSES)
pivot_balance.plot(kind='bar', figsize=(10, 6))
plt.ylabel('Within-split valid pixel fraction')
plt.title('Patient-aware split balance by coarse morphology class')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig(DIRS['qc'] / 'patient_split_balance.png', dpi=180, bbox_inches='tight')
plt.show()

# -----------------------------------------------------------------------------
# Export compact reports to Drive
# -----------------------------------------------------------------------------

image_metadata.to_csv(
    DIRS['metadata'] / 'bcss_image_patient_split_metadata.csv',
    index=False,
)
label_counts.to_csv(
    DIRS['metadata'] / 'bcss_original_label_pixel_counts.csv',
    index=False,
)
coarse_counts.to_csv(
    DIRS['metadata'] / 'bcss_coarse5_pixel_counts.csv',
    index=False,
)
integrity_checks.to_csv(
    DIRS['reports'] / 'integrity_checks.csv',
    index=False,
)
split_summary.to_csv(
    DIRS['reports'] / 'split_summary.csv',
    index=False,
)
coarse_split_balance.to_csv(
    DIRS['reports'] / 'coarse_split_balance.csv',
    index=False,
)
label_totals.to_csv(
    DIRS['reports'] / 'original_label_distribution.csv',
    index=False,
)

ontology = pd.DataFrame([
    {
        'original_code': code,
        'original_label': label,
        'coarse5_label': (
            'ignore' if code in IGNORE_LABELS else COARSE5_MAP.get(code, 'unmapped')
        ),
    }
    for code, label in LABEL_MAP.items()
])
ontology.to_csv(
    DIRS['metadata'] / 'bcss_label_ontology.csv',
    index=False,
)

excel_path = DIRS['reports'] / 'Phase_08A_BCSS_Storage_Light_Audit.xlsx'
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    integrity_checks.to_excel(writer, sheet_name='integrity_checks', index=False)
    split_summary.to_excel(writer, sheet_name='split_summary', index=False)
    coarse_split_balance.to_excel(writer, sheet_name='coarse_balance', index=False)
    label_totals.to_excel(writer, sheet_name='label_distribution', index=False)
    ontology.to_excel(writer, sheet_name='label_ontology', index=False)
    image_metadata.to_excel(writer, sheet_name='image_metadata', index=False)

all_checks_passed = bool(integrity_checks['pass'].all())
summary = {
    'phase': 'Phase_08A_BCSS_Storage_Light_Audit',
    'status': 'complete' if all_checks_passed else 'complete_with_integrity_warnings',
    'selected_huggingface_source': selected_source,
    'license': 'CC0-1.0',
    'raw_data_storage_policy': 'temporary Colab /content cache only',
    'raw_data_copied_to_drive': False,
    'images': int(len(image_metadata)),
    'patients': int(image_metadata['patient_id'].nunique()),
    'mask_label_range_observed': [
        int(image_metadata['min_label'].min()),
        int(image_metadata['max_label'].max()),
    ],
    'split_patient_counts': {
        row['split']: int(row['patients'])
        for _, row in split_summary.iterrows()
    },
    'patient_overlap': int(patient_overlap),
    'all_integrity_checks_passed': all_checks_passed,
    'coarse5_task': COARSE5_CLASSES,
    'ignore_labels': sorted(IGNORE_LABELS),
    'next_phase_if_clean': (
        'Phase 08B patient-aware five-class tissue segmentation baseline with '
        'tumor/stroma/inflammatory/necrosis/other supervision and uncertainty-aware '
        'morphology feature extraction.'
    ),
    'scientific_rules': [
        'Preserve original 22-class masks in all metadata.',
        'Use patient-disjoint splits only.',
        'Exclude outside_roi, exclude, and undetermined pixels from training loss.',
        'Report five-class macro Dice and per-class Dice/IoU.',
        'Treat lymphocytic and necrosis labels as higher-uncertainty classes.',
        'Do not use BACH images or labels for segmentation model selection.',
    ],
}

(PHASE_ROOT / 'phase_summary.json').write_text(json.dumps(summary, indent=2))
(PHASE_ROOT / 'README.txt').write_text(
    'Phase 08A downloads BCSS into Colab temporary storage and writes only compact '
    'metadata, reports, and figures to Google Drive. The original 22-class masks '
    'are preserved in the audit, while a documented five-class reduction is '
    'prepared for the next morphology-segmentation phase.\n'
)

source_manifest = {
    'mirror_used': selected_source,
    'fallback_candidates': HF_CANDIDATES,
    'original_project': 'PathologyDataScience/BCSS',
    'expected_download_size_gb': 4.91,
    'cache_location': str(TEMP_CACHE),
    'persistent_raw_storage': False,
}
(PHASE_ROOT / 'dataset_source_manifest.json').write_text(
    json.dumps(source_manifest, indent=2)
)

print(json.dumps(summary, indent=2))
print('Excel report:', excel_path)
print('Phase folder:', PHASE_ROOT)

# Raw files remain only in /content and disappear when the runtime is deleted.
# The user may remove them immediately after verifying the reports.
gc.collect()
