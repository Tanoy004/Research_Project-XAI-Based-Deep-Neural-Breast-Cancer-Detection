# RarePath Phase 08A — BRACS Acquisition, Hierarchy, and Patient-Split Integrity Audit

from google.colab import drive

drive.mount('/content/drive')

import json
import re
import shutil
import warnings
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from tqdm.auto import tqdm

warnings.filterwarnings('ignore')
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -----------------------------------------------------------------------------
# Paths and settings
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path('/content/drive/MyDrive/RarePath_BreakHis_Project')
SHARED_ROOT = PROJECT_ROOT / '00_Shared_Data'
BRACS_ROOT = SHARED_ROOT / 'BRACS'
PHASE_ROOT = PROJECT_ROOT / 'Phase_08A_BRACS_Acquisition_Hierarchy_Audit'

DIRS = {
    'metadata': PHASE_ROOT / 'metadata',
    'reports': PHASE_ROOT / 'reports',
    'figures': PHASE_ROOT / 'figures',
    'montages': PHASE_ROOT / 'figures' / 'montages',
    'qc': PHASE_ROOT / 'figures' / 'qc',
}
for folder in [BRACS_ROOT, *DIRS.values()]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 2026
QUICK_QC = True
QC_IMAGES_PER_CLASS = 80 if QUICK_QC else None
AUTO_EXTRACT_ZIPS = True

LABELS = ['N', 'PB', 'UDH', 'FEA', 'ADH', 'DCIS', 'IC']
COARSE_MAP = {
    'N': 'Benign_NonAtypical',
    'PB': 'Benign_NonAtypical',
    'UDH': 'Benign_NonAtypical',
    'FEA': 'Atypical',
    'ADH': 'Atypical',
    'DCIS': 'Malignant',
    'IC': 'Malignant',
}

# Reference counts from the BRACS publication. These are used for comparison,
# not as blind hard assertions because public dataset versions may differ.
REFERENCE_ROI_TOTAL = 4539
REFERENCE_WSI_WITH_ROI = 387
REFERENCE_PATIENTS_ROI = 151
REFERENCE_ROI_SPLIT = {'train': 3657, 'validation': 312, 'test': 570}
REFERENCE_PATIENT_SPLIT = {'train': 106, 'validation': 15, 'test': 30}
REFERENCE_ROI_CLASS = {
    'N': 484,
    'PB': 836,
    'UDH': 517,
    'FEA': 756,
    'ADH': 507,
    'DCIS': 790,
    'IC': 649,
}

print('BRACS raw-data root:', BRACS_ROOT)
print('Phase output root:', PHASE_ROOT)

# -----------------------------------------------------------------------------
# Download checklist
# -----------------------------------------------------------------------------

checklist = f'''BRACS MANUAL DOWNLOAD CHECKLIST

1. Register on the official BRACS website using complete institutional details.
2. Accept the dataset rules and terms.
3. Download at minimum:
   - Region of Interest Set
   - BRACS summary XLSX file containing WSI, split, patient ID, and ROI counts
4. Keep the original internal folder structure.
5. Place archives or extracted folders under:
   {BRACS_ROOT}
6. Optional later download:
   - Whole Slide Image Set
   - Whole Slide Image Annotations

Phase 08A intentionally does not bypass registration or FTP access controls.
'''
(BRACS_ROOT / 'BRACS_DOWNLOAD_CHECKLIST.txt').write_text(checklist)
print(checklist)

# -----------------------------------------------------------------------------
# Extract any archives placed in Drive
# -----------------------------------------------------------------------------

if AUTO_EXTRACT_ZIPS:
    archives = sorted(BRACS_ROOT.rglob('*.zip'))
    print('ZIP archives found:', len(archives))
    for archive_path in archives:
        extraction_dir = archive_path.with_suffix('')
        marker = extraction_dir / '.extraction_complete'
        if marker.exists():
            print('Already extracted:', archive_path.name)
            continue
        extraction_dir.mkdir(parents=True, exist_ok=True)
        print('Extracting:', archive_path)
        with zipfile.ZipFile(archive_path, 'r') as archive:
            archive.extractall(extraction_dir)
        marker.write_text('complete')

# -----------------------------------------------------------------------------
# Discover BRACS data
# -----------------------------------------------------------------------------

roi_paths = sorted([
    path for path in BRACS_ROOT.rglob('*.png')
    if re.match(r'^BRACS_\d+_(N|PB|UDH|FEA|ADH|DCIS|IC)_\d+\.png$', path.name, re.I)
])

wsi_paths = sorted([
    path for path in BRACS_ROOT.rglob('*.svs')
    if re.match(r'^BRACS_\d+\.svs$', path.name, re.I)
])

summary_candidates = sorted([
    path for path in BRACS_ROOT.rglob('*.xlsx')
    if not path.name.startswith('~$')
])

print('ROI PNG files:', len(roi_paths))
print('WSI SVS files:', len(wsi_paths))
print('Summary XLSX candidates:', len(summary_candidates))
for path in summary_candidates[:20]:
    print('  ', path)

if len(roi_paths) == 0 or len(summary_candidates) == 0:
    status = {
        'phase': 'Phase_08A_BRACS_Acquisition_Hierarchy_Audit',
        'status': 'waiting_for_registered_BRACS_download',
        'roi_png_files_found': len(roi_paths),
        'wsi_svs_files_found': len(wsi_paths),
        'summary_xlsx_files_found': len(summary_candidates),
        'required_location': str(BRACS_ROOT),
        'required_items': [
            'Region of Interest Set',
            'BRACS summary XLSX with patient IDs and reference splits',
        ],
    }
    (PHASE_ROOT / 'phase_summary.json').write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))
    raise RuntimeError(
        'BRACS data are not complete yet. Follow the checklist printed above, '
        'place the ROI set and summary XLSX under the BRACS Drive folder, and rerun.'
    )

# -----------------------------------------------------------------------------
# Parse ROI filenames and folder-derived split information
# -----------------------------------------------------------------------------

ROI_PATTERN = re.compile(
    r'^BRACS_(?P<wsi_id>\d+)_(?P<label>N|PB|UDH|FEA|ADH|DCIS|IC)_(?P<roi_index>\d+)\.png$',
    re.I,
)


def normalize_split_from_path(path):
    parts = [part.lower().replace(' ', '').replace('_', '') for part in path.parts]
    if any(part in {'train', 'training', 'trainingset'} for part in parts):
        return 'train'
    if any(part in {'validation', 'valid', 'val', 'validationset'} for part in parts):
        return 'validation'
    if any(part in {'test', 'testing', 'testset'} for part in parts):
        return 'test'
    return 'unknown'


roi_rows = []
unparsed = []
for path in roi_paths:
    match = ROI_PATTERN.match(path.name)
    if match is None:
        unparsed.append(str(path))
        continue
    label = match.group('label').upper()
    roi_rows.append({
        'path': str(path),
        'file_name': path.name,
        'wsi_id': int(match.group('wsi_id')),
        'label_7': label,
        'coarse_3': COARSE_MAP[label],
        'roi_index': int(match.group('roi_index')),
        'split_from_path': normalize_split_from_path(path),
    })

roi_metadata = pd.DataFrame(roi_rows)

if len(unparsed) > 0:
    pd.DataFrame({'path': unparsed}).to_csv(
        DIRS['reports'] / 'unparsed_roi_files.csv',
        index=False,
    )

if roi_metadata.empty:
    raise ValueError('No BRACS ROI filenames matched the official naming convention.')

print('Parsed ROI rows:', len(roi_metadata))
print('Unique WSI IDs represented by ROIs:', roi_metadata['wsi_id'].nunique())
print('Path-derived split values:', roi_metadata['split_from_path'].value_counts().to_dict())
print('Seven-class counts:', roi_metadata['label_7'].value_counts().sort_index().to_dict())

# -----------------------------------------------------------------------------
# Load and harmonize the official summary workbook
# -----------------------------------------------------------------------------


def normalized_column_name(value):
    return re.sub(r'[^a-z0-9]+', '', str(value).lower())


def choose_column(columns, keyword_groups, required=True):
    normalized = {column: normalized_column_name(column) for column in columns}
    for keywords in keyword_groups:
        for column, value in normalized.items():
            if all(keyword in value for keyword in keywords):
                return column
    if required:
        raise KeyError(
            f'Could not identify a required column. Available columns: {list(columns)}'
        )
    return None


def read_summary_workbook(path):
    workbook = pd.ExcelFile(path)
    frames = []
    for sheet_name in workbook.sheet_names:
        frame = pd.read_excel(path, sheet_name=sheet_name)
        if frame.dropna(how='all').empty:
            continue
        frame = frame.dropna(how='all').copy()
        frame['source_sheet'] = sheet_name
        frames.append(frame)
    if not frames:
        raise ValueError(f'No non-empty sheets found in {path}')
    return pd.concat(frames, ignore_index=True, sort=False), workbook.sheet_names


summary_path = max(summary_candidates, key=lambda path: path.stat().st_size)
summary_raw, summary_sheets = read_summary_workbook(summary_path)
print('Selected summary workbook:', summary_path)
print('Summary sheets:', summary_sheets)
print('Summary columns:', summary_raw.columns.tolist())

summary_raw.to_csv(
    DIRS['metadata'] / 'bracs_summary_raw_concatenated.csv',
    index=False,
)

wsi_col = choose_column(
    summary_raw.columns,
    [
        ('wsi', 'id'),
        ('slide', 'id'),
        ('image', 'id'),
        ('filename',),
        ('file', 'name'),
    ],
)
patient_col = choose_column(
    summary_raw.columns,
    [
        ('patient', 'id'),
        ('patient',),
        ('case', 'id'),
    ],
)
split_col = choose_column(
    summary_raw.columns,
    [
        ('reference', 'set'),
        ('dataset',),
        ('split',),
        ('set',),
    ],
)
label_col = choose_column(
    summary_raw.columns,
    [
        ('label',),
        ('subtype',),
        ('class',),
        ('diagnosis',),
    ],
)
roi_count_col = choose_column(
    summary_raw.columns,
    [
        ('number', 'roi'),
        ('num', 'roi'),
        ('roi', 'count'),
        ('rois',),
    ],
    required=False,
)

print('Resolved summary columns:')
print('  WSI:', wsi_col)
print('  Patient:', patient_col)
print('  Split:', split_col)
print('  Label:', label_col)
print('  ROI count:', roi_count_col)


def extract_wsi_id(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r'(?:BRACS[_-]?)?(\d+)', str(value), re.I)
    return int(match.group(1)) if match else np.nan


def normalize_split(value):
    text = normalized_column_name(value)
    if text.startswith('train'):
        return 'train'
    if text.startswith('val') or 'validation' in text:
        return 'validation'
    if text.startswith('test'):
        return 'test'
    return 'unknown'


def normalize_label(value):
    text = re.sub(r'[^A-Z0-9]+', '', str(value).upper())
    aliases = {
        'NORMAL': 'N',
        'N': 'N',
        'PATHOLOGICALBENIGN': 'PB',
        'PB': 'PB',
        'UDH': 'UDH',
        'USUALDUCTALHYPERPLASIA': 'UDH',
        'FEA': 'FEA',
        'FLATEPITHELIALATYPIA': 'FEA',
        'ADH': 'ADH',
        'ATYPICALDUCTALHYPERPLASIA': 'ADH',
        'DCIS': 'DCIS',
        'DUCTALCARCINOMAINSITU': 'DCIS',
        'IC': 'IC',
        'INVASIVECARCINOMA': 'IC',
    }
    return aliases.get(text, text if text in LABELS else 'UNKNOWN')


summary = pd.DataFrame({
    'wsi_id': summary_raw[wsi_col].apply(extract_wsi_id),
    'patient_id': summary_raw[patient_col].astype(str).str.strip(),
    'split_summary': summary_raw[split_col].apply(normalize_split),
    'wsi_label_7': summary_raw[label_col].apply(normalize_label),
    'source_sheet': summary_raw['source_sheet'],
})
if roi_count_col is not None:
    summary['reported_roi_count'] = pd.to_numeric(
        summary_raw[roi_count_col],
        errors='coerce',
    )

summary = summary.dropna(subset=['wsi_id']).copy()
summary['wsi_id'] = summary['wsi_id'].astype(int)
summary = summary.drop_duplicates(subset=['wsi_id'], keep='first').reset_index(drop=True)

summary.to_csv(
    DIRS['metadata'] / 'bracs_summary_harmonized.csv',
    index=False,
)

print('Harmonized summary WSIs:', len(summary))
print('Harmonized summary patients:', summary['patient_id'].nunique())
print('Summary split counts:', summary['split_summary'].value_counts().to_dict())

# -----------------------------------------------------------------------------
# Join ROI files to patient and official split metadata
# -----------------------------------------------------------------------------

roi_metadata = roi_metadata.merge(
    summary,
    on='wsi_id',
    how='left',
    validate='many_to_one',
)

roi_metadata['split'] = np.where(
    roi_metadata['split_summary'].isin(['train', 'validation', 'test']),
    roi_metadata['split_summary'],
    roi_metadata['split_from_path'],
)

roi_metadata['label_match_summary'] = (
    roi_metadata['wsi_label_7'].isin(LABELS)
    & (roi_metadata['label_7'] == roi_metadata['wsi_label_7'])
)

roi_metadata['boundary_family'] = roi_metadata['label_7'].map({
    'N': 'Normal_Baseline',
    'PB': 'Benign_Other',
    'UDH': 'Intraductal_NonAtypical',
    'FEA': 'Atypical_Flat',
    'ADH': 'Intraductal_Atypical',
    'DCIS': 'Intraductal_Malignant',
    'IC': 'Invasive_Malignant',
})

roi_metadata.to_csv(
    DIRS['metadata'] / 'bracs_roi_patient_harmonized_metadata.csv',
    index=False,
)

missing_patient = int(roi_metadata['patient_id'].isna().sum())
missing_split = int((roi_metadata['split'] == 'unknown').sum())

print('Missing patient mapping:', missing_patient)
print('Unknown split rows:', missing_split)
print('Observed ROI split counts:', roi_metadata['split'].value_counts().to_dict())
print('Observed ROI class counts:', roi_metadata['label_7'].value_counts().sort_index().to_dict())

# -----------------------------------------------------------------------------
# Leakage and integrity checks
# -----------------------------------------------------------------------------

split_names = ['train', 'validation', 'test']
patient_sets = {
    split: set(
        roi_metadata.loc[roi_metadata['split'] == split, 'patient_id']
        .dropna()
        .astype(str)
    )
    for split in split_names
}
wsi_sets = {
    split: set(
        roi_metadata.loc[roi_metadata['split'] == split, 'wsi_id']
    )
    for split in split_names
}

leakage_rows = []
for i, first in enumerate(split_names):
    for second in split_names[i + 1:]:
        leakage_rows.append({
            'split_a': first,
            'split_b': second,
            'patient_overlap': len(patient_sets[first] & patient_sets[second]),
            'wsi_overlap': len(wsi_sets[first] & wsi_sets[second]),
        })
leakage_audit = pd.DataFrame(leakage_rows)

duplicate_roi_names = int(roi_metadata['file_name'].duplicated().sum())
conflicting_roi_labels = int(
    (roi_metadata.groupby('file_name')['label_7'].nunique() > 1).sum()
)
wsi_split_conflicts = int(
    (roi_metadata.groupby('wsi_id')['split'].nunique() > 1).sum()
)
wsi_patient_conflicts = int(
    (roi_metadata.groupby('wsi_id')['patient_id'].nunique() > 1).sum()
)

integrity_checks = pd.DataFrame([
    {'check': 'ROI rows parsed', 'value': len(roi_metadata), 'pass': len(roi_metadata) > 0},
    {'check': 'All 7 labels represented', 'value': roi_metadata['label_7'].nunique(), 'pass': set(roi_metadata['label_7']) == set(LABELS)},
    {'check': 'Missing patient mappings', 'value': missing_patient, 'pass': missing_patient == 0},
    {'check': 'Unknown split rows', 'value': missing_split, 'pass': missing_split == 0},
    {'check': 'Duplicate ROI filenames', 'value': duplicate_roi_names, 'pass': duplicate_roi_names == 0},
    {'check': 'Conflicting ROI labels', 'value': conflicting_roi_labels, 'pass': conflicting_roi_labels == 0},
    {'check': 'WSIs appearing in multiple splits', 'value': wsi_split_conflicts, 'pass': wsi_split_conflicts == 0},
    {'check': 'WSIs mapped to multiple patients', 'value': wsi_patient_conflicts, 'pass': wsi_patient_conflicts == 0},
    {'check': 'Patient overlap across splits', 'value': int(leakage_audit['patient_overlap'].sum()), 'pass': int(leakage_audit['patient_overlap'].sum()) == 0},
    {'check': 'WSI overlap across splits', 'value': int(leakage_audit['wsi_overlap'].sum()), 'pass': int(leakage_audit['wsi_overlap'].sum()) == 0},
])

display(integrity_checks)
display(leakage_audit)

integrity_checks.to_csv(
    DIRS['reports'] / 'integrity_checks.csv',
    index=False,
)
leakage_audit.to_csv(
    DIRS['reports'] / 'split_leakage_audit.csv',
    index=False,
)

# -----------------------------------------------------------------------------
# Reference-count comparison
# -----------------------------------------------------------------------------

observed_split_counts = roi_metadata['split'].value_counts().to_dict()
observed_patient_counts = (
    roi_metadata.groupby('split')['patient_id'].nunique().to_dict()
)
observed_class_counts = roi_metadata['label_7'].value_counts().to_dict()

reference_rows = [
    {
        'scope': 'overall',
        'item': 'ROI total',
        'observed': int(len(roi_metadata)),
        'reference': REFERENCE_ROI_TOTAL,
    },
    {
        'scope': 'overall',
        'item': 'WSIs represented by ROI set',
        'observed': int(roi_metadata['wsi_id'].nunique()),
        'reference': REFERENCE_WSI_WITH_ROI,
    },
    {
        'scope': 'overall',
        'item': 'Patients represented by ROI set',
        'observed': int(roi_metadata['patient_id'].nunique()),
        'reference': REFERENCE_PATIENTS_ROI,
    },
]
for split in split_names:
    reference_rows.append({
        'scope': 'split_roi',
        'item': split,
        'observed': int(observed_split_counts.get(split, 0)),
        'reference': REFERENCE_ROI_SPLIT[split],
    })
    reference_rows.append({
        'scope': 'split_patient',
        'item': split,
        'observed': int(observed_patient_counts.get(split, 0)),
        'reference': REFERENCE_PATIENT_SPLIT[split],
    })
for label in LABELS:
    reference_rows.append({
        'scope': 'class_roi',
        'item': label,
        'observed': int(observed_class_counts.get(label, 0)),
        'reference': REFERENCE_ROI_CLASS[label],
    })

reference_comparison = pd.DataFrame(reference_rows)
reference_comparison['difference'] = (
    reference_comparison['observed'] - reference_comparison['reference']
)
reference_comparison['matches_reference'] = reference_comparison['difference'] == 0

display(reference_comparison)
reference_comparison.to_csv(
    DIRS['reports'] / 'published_count_comparison.csv',
    index=False,
)

# -----------------------------------------------------------------------------
# Image QC
# -----------------------------------------------------------------------------

qc_sample_parts = []
for label, group in roi_metadata.groupby('label_7'):
    n = len(group) if QC_IMAGES_PER_CLASS is None else min(QC_IMAGES_PER_CLASS, len(group))
    qc_sample_parts.append(group.sample(n=n, random_state=SEED))
qc_sample = pd.concat(qc_sample_parts, ignore_index=True)


def image_qc(row):
    image = cv2.imread(row['path'])
    if image is None:
        return {'file_name': row['file_name'], 'read_success': False}
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = gray.shape
    return {
        'file_name': row['file_name'],
        'label_7': row['label_7'],
        'split': row['split'],
        'patient_id': row['patient_id'],
        'wsi_id': row['wsi_id'],
        'read_success': True,
        'width': int(width),
        'height': int(height),
        'aspect_ratio': float(width / max(height, 1)),
        'megapixels': float(width * height / 1_000_000),
        'mean_red': float(rgb[:, :, 0].mean()),
        'mean_green': float(rgb[:, :, 1].mean()),
        'mean_blue': float(rgb[:, :, 2].mean()),
        'mean_saturation': float(hsv[:, :, 1].mean()),
        'mean_brightness': float(gray.mean()),
        'blur_laplacian': float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        'white_fraction': float((gray > 240).mean()),
    }

qc_rows = [
    image_qc(row)
    for _, row in tqdm(
        qc_sample.iterrows(),
        total=len(qc_sample),
        desc='BRACS ROI quality audit',
    )
]
qc_df = pd.DataFrame(qc_rows)
qc_df.to_csv(
    DIRS['reports'] / 'roi_image_qc_sample.csv',
    index=False,
)

qc_summary = (
    qc_df[qc_df['read_success'] == True]
    .groupby('label_7')
    .agg(
        audited_images=('file_name', 'size'),
        median_width=('width', 'median'),
        median_height=('height', 'median'),
        median_megapixels=('megapixels', 'median'),
        median_brightness=('mean_brightness', 'median'),
        median_saturation=('mean_saturation', 'median'),
        median_blur=('blur_laplacian', 'median'),
        median_white_fraction=('white_fraction', 'median'),
    )
    .reset_index()
)
display(qc_summary)

# -----------------------------------------------------------------------------
# Seven-class montage
# -----------------------------------------------------------------------------

montage_parts = []
for label in LABELS:
    group = roi_metadata[roi_metadata['label_7'] == label]
    montage_parts.append(group.sample(n=min(4, len(group)), random_state=SEED))
montage_df = pd.concat(montage_parts, ignore_index=True)

plt.figure(figsize=(16, 28))
for index, row in montage_df.iterrows():
    image = Image.open(row['path']).convert('RGB')
    plt.subplot(7, 4, index + 1)
    plt.imshow(image)
    plt.axis('off')
    plt.title(
        f"{row['label_7']} | {row['coarse_3']}\n"
        f"split={row['split']} | WSI={row['wsi_id']}"
    )
plt.tight_layout()
montage_path = DIRS['montages'] / 'bracs_seven_class_montage.png'
plt.savefig(montage_path, dpi=180, bbox_inches='tight')
plt.show()

# -----------------------------------------------------------------------------
# Hierarchy and task registry
# -----------------------------------------------------------------------------

ontology = pd.DataFrame([
    {'label_7': 'N', 'coarse_3': 'Benign_NonAtypical', 'clinical_role': 'Normal tissue', 'boundary_family': 'Normal_Baseline'},
    {'label_7': 'PB', 'coarse_3': 'Benign_NonAtypical', 'clinical_role': 'Pathological benign lesion', 'boundary_family': 'Benign_Other'},
    {'label_7': 'UDH', 'coarse_3': 'Benign_NonAtypical', 'clinical_role': 'Non-atypical intraductal proliferation', 'boundary_family': 'Intraductal_NonAtypical'},
    {'label_7': 'FEA', 'coarse_3': 'Atypical', 'clinical_role': 'Flat epithelial atypia', 'boundary_family': 'Atypical_Flat'},
    {'label_7': 'ADH', 'coarse_3': 'Atypical', 'clinical_role': 'Atypical intraductal proliferation', 'boundary_family': 'Intraductal_Atypical'},
    {'label_7': 'DCIS', 'coarse_3': 'Malignant', 'clinical_role': 'In-situ carcinoma', 'boundary_family': 'Intraductal_Malignant'},
    {'label_7': 'IC', 'coarse_3': 'Malignant', 'clinical_role': 'Invasive carcinoma', 'boundary_family': 'Invasive_Malignant'},
])

task_registry = pd.DataFrame([
    {
        'task_id': 'T1_COARSE_3',
        'task_name': 'Coarse lesion type',
        'labels': 'Benign_NonAtypical | Atypical | Malignant',
        'primary_metric': 'macro-F1',
        'role': 'Primary hierarchical parent task',
    },
    {
        'task_id': 'T2_FINE_7',
        'task_name': 'Seven-class subtype classification',
        'labels': 'N | PB | UDH | FEA | ADH | DCIS | IC',
        'primary_metric': 'macro-F1',
        'role': 'Primary fine-grained child task',
    },
    {
        'task_id': 'T3_INTRADUCTAL_BOUNDARY',
        'task_name': 'UDH-ADH-DCIS boundary classification',
        'labels': 'UDH | ADH | DCIS',
        'primary_metric': 'macro-F1 and pairwise AUROC',
        'role': 'Core technical boundary task',
    },
    {
        'task_id': 'T4_ATYPIA_DETECTION',
        'task_name': 'Atypical lesion detection',
        'labels': 'FEA or ADH vs remaining classes',
        'primary_metric': 'AUROC and AUPRC',
        'role': 'Rare/clinically challenging lesion task',
    },
    {
        'task_id': 'T5_MALIGNANT_SUBTYPE',
        'task_name': 'DCIS versus IC',
        'labels': 'DCIS | IC',
        'primary_metric': 'balanced accuracy and AUROC',
        'role': 'In-situ versus invasive boundary',
    },
])

ontology.to_csv(
    DIRS['metadata'] / 'bracs_hierarchical_ontology.csv',
    index=False,
)
task_registry.to_csv(
    DIRS['metadata'] / 'bracs_task_registry.csv',
    index=False,
)

# -----------------------------------------------------------------------------
# Export report and phase summary
# -----------------------------------------------------------------------------

class_split_table = (
    roi_metadata.groupby(['split', 'coarse_3', 'label_7'])
    .agg(
        rois=('file_name', 'size'),
        wsis=('wsi_id', 'nunique'),
        patients=('patient_id', 'nunique'),
    )
    .reset_index()
)

patient_split_table = (
    roi_metadata.groupby('split')
    .agg(
        rois=('file_name', 'size'),
        wsis=('wsi_id', 'nunique'),
        patients=('patient_id', 'nunique'),
    )
    .reset_index()
)

excel_path = DIRS['reports'] / 'Phase_08A_BRACS_Acquisition_Hierarchy_Audit.xlsx'
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    integrity_checks.to_excel(writer, sheet_name='integrity_checks', index=False)
    leakage_audit.to_excel(writer, sheet_name='leakage_audit', index=False)
    reference_comparison.to_excel(writer, sheet_name='reference_counts', index=False)
    patient_split_table.to_excel(writer, sheet_name='patient_splits', index=False)
    class_split_table.to_excel(writer, sheet_name='class_splits', index=False)
    qc_summary.to_excel(writer, sheet_name='image_qc_summary', index=False)
    ontology.to_excel(writer, sheet_name='ontology', index=False)
    task_registry.to_excel(writer, sheet_name='task_registry', index=False)
    summary.to_excel(writer, sheet_name='official_summary', index=False)
    roi_metadata.to_excel(writer, sheet_name='roi_metadata', index=False)

all_integrity_passed = bool(integrity_checks['pass'].all())
phase_summary = {
    'phase': 'Phase_08A_BRACS_Acquisition_Hierarchy_Audit',
    'status': 'complete' if all_integrity_passed else 'complete_with_integrity_warnings',
    'roi_files': int(len(roi_metadata)),
    'wsi_ids_with_rois': int(roi_metadata['wsi_id'].nunique()),
    'patients_with_rois': int(roi_metadata['patient_id'].nunique()),
    'seven_classes': sorted(roi_metadata['label_7'].unique().tolist()),
    'coarse_classes': sorted(roi_metadata['coarse_3'].unique().tolist()),
    'split_counts': {key: int(value) for key, value in observed_split_counts.items()},
    'patient_split_counts': {key: int(value) for key, value in observed_patient_counts.items()},
    'class_counts': {key: int(value) for key, value in observed_class_counts.items()},
    'patient_overlap_total': int(leakage_audit['patient_overlap'].sum()),
    'wsi_overlap_total': int(leakage_audit['wsi_overlap'].sum()),
    'all_integrity_checks_passed': all_integrity_passed,
    'published_reference_counts_match_exactly': bool(reference_comparison['matches_reference'].all()),
    'next_phase_if_clean': (
        'Phase 08B patient-aware hierarchical foundation-feature baselines with '
        'coarse/fine consistency and dedicated UDH-ADH-DCIS boundary evaluation.'
    ),
    'scientific_rules': [
        'Use the official BRACS patient-disjoint train/validation/test sets.',
        'Do not collapse atypical lesions into benign or malignant during training.',
        'Report both 3-class coarse and 7-class fine-grained performance.',
        'Treat UDH-ADH-DCIS as a dedicated diagnostic boundary task.',
        'Use ROI-level experiments first; WSI MIL follows only after ROI integrity is confirmed.',
    ],
}

(PHASE_ROOT / 'phase_summary.json').write_text(json.dumps(phase_summary, indent=2))
(PHASE_ROOT / 'README.txt').write_text(
    'Phase 08A audits the registered BRACS ROI set, official summary workbook, '
    'patient-separated reference splits, seven-class hierarchy, image quality, '
    'and task definitions. No model is trained in this phase.\n'
)

print(json.dumps(phase_summary, indent=2))
print('Excel report:', excel_path)
print('Phase folder:', PHASE_ROOT)
