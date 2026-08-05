# RarePath Phase 07 — SCALE-SAFE
# Scale-Aligned Pathology Foundation Features with Source-Support-Aware External Evaluation

from google.colab import drive

drive.mount('/content/drive')

import gc
import json
import os
import random
import warnings
from pathlib import Path

import cv2
import joblib
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoModel

warnings.filterwarnings('ignore')
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path('/content/drive/MyDrive/RarePath_BreakHis_Project')
SHARED_ROOT = PROJECT_ROOT / '00_Shared_Data'
PHASE01_ROOT = PROJECT_ROOT / 'Phase_01_Original_Image_Audit'
PHASE05_ROOT = PROJECT_ROOT / 'Phase_05_BACH_External_Validation'
PHASE_ROOT = PROJECT_ROOT / 'Phase_07_SCALE_SAFE_Foundation_Validation'

DIRS = {
    'metadata': PHASE_ROOT / 'metadata',
    'tiles': PHASE_ROOT / 'tiles',
    'embeddings': PHASE_ROOT / 'embeddings',
    'folds': PHASE_ROOT / 'folds',
    'models': PHASE_ROOT / 'models',
    'predictions': PHASE_ROOT / 'predictions',
    'reports': PHASE_ROOT / 'reports',
    'figures': PHASE_ROOT / 'figures',
    'montages': PHASE_ROOT / 'figures' / 'montages',
    'embedding_space': PHASE_ROOT / 'figures' / 'embedding_space',
    'support': PHASE_ROOT / 'figures' / 'support',
    'errors': PHASE_ROOT / 'figures' / 'errors',
    'calibration': PHASE_ROOT / 'figures' / 'calibration',
}
for folder in DIRS.values():
    folder.mkdir(parents=True, exist_ok=True)

HF_HOME = SHARED_ROOT / 'HuggingFace_Cache'
HF_HOME.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = str(HF_HOME)

SEED = 2026
FOUNDATION_MODEL = 'owkin/phikon-v2'
TILE_SIZE = 224
BREAKHIS_40_TO_20_SCALE = 0.50
MAX_BREAKHIS_TILES_PER_IMAGE = 3
MAX_BACH_TILES_PER_IMAGE = 12
FEATURE_BATCH_SIZE = 8
NUM_WORKERS = 2
OUTER_FOLDS = 5
LOGISTIC_C_GRID = [0.01, 0.1, 1.0, 10.0]
SOURCE_SUPPORT_QUANTILE = 0.05
MIN_SUPPORT_VOTE = 0.60
BOOTSTRAP_ITERATIONS = 3000

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print('Device:', DEVICE)
print('Phase root:', PHASE_ROOT)
print('Foundation model:', FOUNDATION_MODEL)

# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------

breakhis_download = Path(kagglehub.dataset_download('ambarish/breakhis'))
image_extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
breakhis_paths = sorted([
    path for path in breakhis_download.rglob('*')
    if path.is_file() and path.suffix.lower() in image_extensions
])
breakhis_lookup = {path.name: str(path) for path in breakhis_paths}

metadata_candidates = [
    PHASE01_ROOT / 'metadata' / 'breakhis_corrected_metadata.csv',
    SHARED_ROOT / 'harmonized_metadata' / 'breakhis_corrected_metadata.csv',
]
metadata_path = next((path for path in metadata_candidates if path.exists()), None)
if metadata_path is None:
    raise FileNotFoundError('Corrected BreakHis metadata was not found.')

breakhis_metadata = pd.read_csv(metadata_path)
breakhis_metadata['path'] = breakhis_metadata['file_name'].map(breakhis_lookup)
breakhis_metadata['path_exists'] = breakhis_metadata['path'].apply(
    lambda value: isinstance(value, str) and Path(value).exists()
)
if not breakhis_metadata['path_exists'].all():
    print(breakhis_metadata[~breakhis_metadata['path_exists']].head())
    raise FileNotFoundError('Some BreakHis paths could not be remapped.')

breakhis_40 = breakhis_metadata[
    breakhis_metadata['magnification'] == 40
].copy().reset_index(drop=True)
breakhis_40['dataset'] = 'BreakHis40'
breakhis_40['image_uid'] = 'BreakHis40::' + breakhis_40['file_name']

bach_metadata_path = (
    PHASE05_ROOT / 'metadata' / 'bach_official_microscopy_metadata.csv'
)
if not bach_metadata_path.exists():
    raise FileNotFoundError('Phase 05 BACH metadata was not found.')

bach_metadata = pd.read_csv(bach_metadata_path)
bach_metadata['path_exists'] = bach_metadata['path'].apply(
    lambda value: Path(value).exists()
)
if not bach_metadata['path_exists'].all():
    raise FileNotFoundError('Some BACH paths are missing.')

expected_bach_counts = {
    'Normal': 100,
    'Benign': 100,
    'InSitu': 100,
    'Invasive': 100,
}
observed_bach_counts = bach_metadata['native_label'].value_counts().to_dict()
if observed_bach_counts != expected_bach_counts:
    raise ValueError(f'BACH composition mismatch: {observed_bach_counts}')

bach_metadata['dataset'] = 'BACH'
bach_metadata['image_uid'] = 'BACH::' + bach_metadata['file_name']
bach_metadata['case_id'] = None

print('BreakHis 40x images:', len(breakhis_40))
print('BreakHis cases represented:', breakhis_40['case_id'].nunique())
print('BACH images:', len(bach_metadata))
print(observed_bach_counts)

# -----------------------------------------------------------------------------
# Tissue-aware scale-aligned tiling
# -----------------------------------------------------------------------------

def tissue_score(image: Image.Image) -> float:
    array = np.asarray(image.convert('RGB'))
    hsv = cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    saturation = float(hsv[:, :, 1].mean() / 255.0)
    white_fraction = float((gray > 235).mean())
    dark_fraction = float((gray < 20).mean())
    return saturation - 0.75 * white_fraction - 0.25 * dark_fraction


def unique_positions(length: int, tile_size: int, stride: int):
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size + 1, stride))
    final_position = length - tile_size
    if final_position not in positions:
        positions.append(final_position)
    return sorted(set(positions))


def crop_with_white_padding(image, left, top, tile_size):
    width, height = image.size
    crop = Image.new('RGB', (tile_size, tile_size), color=(255, 255, 255))
    right = min(width, left + tile_size)
    bottom = min(height, top + tile_size)
    region = image.crop((left, top, right, bottom))
    crop.paste(region, (0, 0))
    return crop


def build_breakhis_tiles(metadata):
    rows = []
    for _, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc='BreakHis 40x to approximate 20x tiling',
    ):
        image = Image.open(row['path']).convert('RGB')
        resized_width = max(
            TILE_SIZE,
            int(round(image.width * BREAKHIS_40_TO_20_SCALE)),
        )
        resized_height = max(
            TILE_SIZE,
            int(round(image.height * BREAKHIS_40_TO_20_SCALE)),
        )
        resized = image.resize(
            (resized_width, resized_height),
            Image.Resampling.LANCZOS,
        )

        x_positions = unique_positions(
            resized_width,
            TILE_SIZE,
            max(1, (resized_width - TILE_SIZE) // 2),
        )
        y_positions = unique_positions(resized_height, TILE_SIZE, TILE_SIZE)
        candidates = []
        for top in y_positions:
            for left in x_positions:
                tile = crop_with_white_padding(resized, left, top, TILE_SIZE)
                candidates.append({
                    'left': left,
                    'top': top,
                    'score': tissue_score(tile),
                })

        candidates = sorted(
            candidates,
            key=lambda item: item['score'],
            reverse=True,
        )[:MAX_BREAKHIS_TILES_PER_IMAGE]

        for tile_index, candidate in enumerate(candidates):
            rows.append({
                'dataset': 'BreakHis40',
                'image_uid': row['image_uid'],
                'file_name': row['file_name'],
                'path': row['path'],
                'case_id': row['case_id'],
                'target': int(row['target']),
                'binary_label': row['binary_label'],
                'native_label': row['subtype'],
                'source_magnification': 40,
                'scale_factor': BREAKHIS_40_TO_20_SCALE,
                'left': int(candidate['left']),
                'top': int(candidate['top']),
                'tile_index': int(tile_index),
                'tissue_score': float(candidate['score']),
            })
    return pd.DataFrame(rows)


def build_bach_tiles(metadata):
    rows = []
    for _, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc='BACH native 20x tiling',
    ):
        image = Image.open(row['path']).convert('RGB')
        x_positions = unique_positions(image.width, TILE_SIZE, TILE_SIZE)
        y_positions = unique_positions(image.height, TILE_SIZE, TILE_SIZE)
        candidates = []
        for top in y_positions:
            for left in x_positions:
                tile = crop_with_white_padding(image, left, top, TILE_SIZE)
                candidates.append({
                    'left': left,
                    'top': top,
                    'score': tissue_score(tile),
                })

        candidates = sorted(
            candidates,
            key=lambda item: item['score'],
            reverse=True,
        )[:MAX_BACH_TILES_PER_IMAGE]

        for tile_index, candidate in enumerate(candidates):
            rows.append({
                'dataset': 'BACH',
                'image_uid': row['image_uid'],
                'file_name': row['file_name'],
                'path': row['path'],
                'case_id': None,
                'target': int(row['target']),
                'binary_label': row['binary_label'],
                'native_label': row['native_label'],
                'source_magnification': 20,
                'scale_factor': 1.0,
                'left': int(candidate['left']),
                'top': int(candidate['top']),
                'tile_index': int(tile_index),
                'tissue_score': float(candidate['score']),
            })
    return pd.DataFrame(rows)


breakhis_tile_registry_path = (
    DIRS['tiles'] / 'breakhis_40_to_20_tile_registry.csv'
)
bach_tile_registry_path = DIRS['tiles'] / 'bach_native_20x_tile_registry.csv'

if breakhis_tile_registry_path.exists():
    breakhis_tiles = pd.read_csv(breakhis_tile_registry_path)
else:
    breakhis_tiles = build_breakhis_tiles(breakhis_40)
    breakhis_tiles.to_csv(breakhis_tile_registry_path, index=False)

if bach_tile_registry_path.exists():
    bach_tiles = pd.read_csv(bach_tile_registry_path)
else:
    bach_tiles = build_bach_tiles(bach_metadata)
    bach_tiles.to_csv(bach_tile_registry_path, index=False)

print('BreakHis tiles:', len(breakhis_tiles))
print('BACH tiles:', len(bach_tiles))

# Scale-alignment audit figure
source_example = breakhis_tiles.sample(n=1, random_state=SEED).iloc[0]
bach_example = bach_tiles.sample(n=1, random_state=SEED).iloc[0]
source_original = Image.open(source_example['path']).convert('RGB')
source_resized = source_original.resize(
    (
        max(TILE_SIZE, int(round(source_original.width * source_example['scale_factor']))),
        max(TILE_SIZE, int(round(source_original.height * source_example['scale_factor']))),
    ),
    Image.Resampling.LANCZOS,
)
source_tile = crop_with_white_padding(
    source_resized,
    int(source_example['left']),
    int(source_example['top']),
    TILE_SIZE,
)
bach_original = Image.open(bach_example['path']).convert('RGB')
bach_tile = crop_with_white_padding(
    bach_original,
    int(bach_example['left']),
    int(bach_example['top']),
    TILE_SIZE,
)

plt.figure(figsize=(16, 8))
plt.subplot(2, 2, 1)
plt.imshow(source_original)
plt.axis('off')
plt.title('BreakHis original 40x')
plt.subplot(2, 2, 2)
plt.imshow(source_tile)
plt.axis('off')
plt.title('BreakHis approximate 20x tile')
plt.subplot(2, 2, 3)
plt.imshow(bach_original)
plt.axis('off')
plt.title(f"BACH original 20x — {bach_example['native_label']}")
plt.subplot(2, 2, 4)
plt.imshow(bach_tile)
plt.axis('off')
plt.title('BACH native 20x tile')
plt.tight_layout()
plt.savefig(
    DIRS['montages'] / 'scale_alignment_audit.png',
    dpi=180,
    bbox_inches='tight',
)
plt.show()

# -----------------------------------------------------------------------------
# Frozen Phikon-v2 feature extraction
# -----------------------------------------------------------------------------

PHIKON_MEAN = [0.485, 0.456, 0.406]
PHIKON_STD = [0.229, 0.224, 0.225]
tile_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(PHIKON_MEAN, PHIKON_STD),
])


class FoundationTileDataset(Dataset):
    def __init__(self, tile_dataframe):
        self.tile_dataframe = tile_dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.tile_dataframe)

    def __getitem__(self, index):
        row = self.tile_dataframe.iloc[index]
        image = Image.open(row['path']).convert('RGB')
        scale_factor = float(row['scale_factor'])
        if scale_factor != 1.0:
            image = image.resize(
                (
                    max(TILE_SIZE, int(round(image.width * scale_factor))),
                    max(TILE_SIZE, int(round(image.height * scale_factor))),
                ),
                Image.Resampling.LANCZOS,
            )
        tile = crop_with_white_padding(
            image,
            int(row['left']),
            int(row['top']),
            TILE_SIZE,
        )
        return tile_transform(tile), index


model_dtype = torch.float16 if DEVICE.type == 'cuda' else torch.float32
foundation_model = AutoModel.from_pretrained(
    FOUNDATION_MODEL,
    torch_dtype=model_dtype,
    low_cpu_mem_usage=True,
)
foundation_model = foundation_model.to(DEVICE)
foundation_model.eval()
for parameter in foundation_model.parameters():
    parameter.requires_grad = False


@torch.inference_mode()
def extract_features(tile_dataframe, output_path):
    if output_path.exists():
        cached = np.load(output_path).astype(np.float32)
        if cached.shape[0] == len(tile_dataframe):
            print('Loaded cached embeddings:', output_path)
            return cached
        print('Cached embedding row count mismatch. Re-extracting.')

    dataset = FoundationTileDataset(tile_dataframe)
    loader = DataLoader(
        dataset,
        batch_size=FEATURE_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    feature_batches = []
    index_batches = []

    for tensors, indices in tqdm(loader, desc=f'Extracting {output_path.stem}'):
        tensors = tensors.to(
            DEVICE,
            dtype=model_dtype,
            non_blocking=True,
        )
        outputs = foundation_model(pixel_values=tensors)
        features = outputs.last_hidden_state[:, 0, :]
        features = torch.nn.functional.normalize(features.float(), dim=1)
        feature_batches.append(features.cpu().numpy())
        index_batches.append(indices.numpy())

    feature_matrix = np.concatenate(feature_batches, axis=0)
    extracted_indices = np.concatenate(index_batches, axis=0)
    if not np.array_equal(extracted_indices, np.arange(len(tile_dataframe))):
        raise ValueError('Feature extraction order mismatch.')

    np.save(output_path, feature_matrix.astype(np.float16))
    return feature_matrix


breakhis_tile_embedding_path = (
    DIRS['embeddings'] / 'breakhis40_phikonv2_tile_embeddings.npy'
)
bach_tile_embedding_path = (
    DIRS['embeddings'] / 'bach_phikonv2_tile_embeddings.npy'
)

breakhis_tile_features = extract_features(
    breakhis_tiles,
    breakhis_tile_embedding_path,
)
bach_tile_features = extract_features(
    bach_tiles,
    bach_tile_embedding_path,
)

print('BreakHis tile feature shape:', breakhis_tile_features.shape)
print('BACH tile feature shape:', bach_tile_features.shape)

# Free the large encoder before statistical modeling.
del foundation_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# -----------------------------------------------------------------------------
# Tile-to-image aggregation
# -----------------------------------------------------------------------------

def aggregate_image_features(tile_dataframe, tile_features):
    image_rows = []
    image_features = []
    grouped_indices = tile_dataframe.groupby('image_uid', sort=False).indices

    for image_uid, indices in grouped_indices.items():
        indices = np.asarray(indices)
        group = tile_dataframe.iloc[indices]
        mean_feature = tile_features[indices].mean(axis=0)
        mean_feature = mean_feature / np.clip(
            np.linalg.norm(mean_feature),
            1e-12,
            None,
        )
        first = group.iloc[0]
        image_rows.append({
            'image_uid': image_uid,
            'dataset': first['dataset'],
            'file_name': first['file_name'],
            'path': first['path'],
            'case_id': first['case_id'],
            'target': int(first['target']),
            'binary_label': first['binary_label'],
            'native_label': first['native_label'],
            'tiles': int(len(group)),
            'mean_tissue_score': float(group['tissue_score'].mean()),
        })
        image_features.append(mean_feature)

    return pd.DataFrame(image_rows), np.vstack(image_features).astype(np.float32)


source_images, source_features = aggregate_image_features(
    breakhis_tiles,
    breakhis_tile_features,
)
external_images, external_features = aggregate_image_features(
    bach_tiles,
    bach_tile_features,
)

np.save(
    DIRS['embeddings'] / 'breakhis40_image_embeddings.npy',
    source_features.astype(np.float16),
)
np.save(
    DIRS['embeddings'] / 'bach_image_embeddings.npy',
    external_features.astype(np.float16),
)
source_images.to_csv(
    DIRS['metadata'] / 'breakhis40_image_feature_metadata.csv',
    index=False,
)
external_images.to_csv(
    DIRS['metadata'] / 'bach_image_feature_metadata.csv',
    index=False,
)

# -----------------------------------------------------------------------------
# Nested source-only cross-validation and source support
# -----------------------------------------------------------------------------

case_table = (
    source_images.groupby('case_id')
    .agg(
        target=('target', 'first'),
        binary_label=('binary_label', 'first'),
        images=('image_uid', 'size'),
    )
    .reset_index()
)
if source_images.groupby('case_id')['target'].nunique().max() > 1:
    raise ValueError('Case-level source label conflict.')

outer_splitter = StratifiedKFold(
    n_splits=OUTER_FOLDS,
    shuffle=True,
    random_state=SEED,
)
fold_rows = []
fold_partitions = {}

for fold, (development_case_indices, test_case_indices) in enumerate(
    outer_splitter.split(case_table, case_table['target']),
    start=1,
):
    development_cases = case_table.iloc[
        development_case_indices
    ].reset_index(drop=True)
    test_cases = case_table.iloc[test_case_indices].reset_index(drop=True)
    inner_train_cases, inner_validation_cases = train_test_split(
        development_cases,
        test_size=0.20,
        random_state=SEED + fold,
        stratify=development_cases['target'],
    )

    fold_partitions[fold] = {
        'development': set(development_cases['case_id']),
        'inner_train': set(inner_train_cases['case_id']),
        'inner_validation': set(inner_validation_cases['case_id']),
        'test': set(test_cases['case_id']),
    }
    assert fold_partitions[fold]['inner_train'].isdisjoint(
        fold_partitions[fold]['inner_validation']
    )
    assert fold_partitions[fold]['development'].isdisjoint(
        fold_partitions[fold]['test']
    )

    for split_name, case_ids in fold_partitions[fold].items():
        for case_id in case_ids:
            fold_rows.append({
                'fold': fold,
                'split': split_name,
                'case_id': case_id,
            })

fold_assignments = pd.DataFrame(fold_rows)
fold_assignments.to_csv(
    DIRS['folds'] / 'scale_safe_case_assignments.csv',
    index=False,
)


def safe_auc(targets, probabilities):
    targets = np.asarray(targets)
    if np.unique(targets).size < 2:
        return np.nan
    return roc_auc_score(targets, probabilities)


def calculate_metrics(targets, probabilities):
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    return {
        'accuracy': accuracy_score(targets, predictions),
        'balanced_accuracy': balanced_accuracy_score(targets, predictions),
        'precision': precision_score(targets, predictions, zero_division=0),
        'recall': recall_score(targets, predictions, zero_division=0),
        'f1': f1_score(targets, predictions, zero_division=0),
        'roc_auc': safe_auc(targets, probabilities),
        'auprc': (
            average_precision_score(targets, probabilities)
            if np.unique(targets).size == 2
            else np.nan
        ),
        'brier': brier_score_loss(targets, probabilities),
    }


def case_level_auc(dataframe, probability_column):
    case_predictions = (
        dataframe.groupby(['case_id', 'target'])[probability_column]
        .mean()
        .reset_index()
    )
    return safe_auc(
        case_predictions['target'],
        case_predictions[probability_column],
    )


def cosine_support_score(features, benign_prototype, malignant_prototype):
    benign_similarity = features @ benign_prototype
    malignant_similarity = features @ malignant_prototype
    return np.maximum(benign_similarity, malignant_similarity)


source_oof_rows = []
external_fold_rows = []
fold_model_rows = []
fold_support_rows = []

for fold in range(1, OUTER_FOLDS + 1):
    print('=' * 80)
    print('SCALE-SAFE FOLD', fold)
    print('=' * 80)

    partition = fold_partitions[fold]
    inner_train_mask = source_images['case_id'].isin(partition['inner_train'])
    inner_validation_mask = source_images['case_id'].isin(
        partition['inner_validation']
    )
    development_mask = source_images['case_id'].isin(partition['development'])
    test_mask = source_images['case_id'].isin(partition['test'])

    X_inner_train = source_features[inner_train_mask.values]
    y_inner_train = source_images.loc[inner_train_mask, 'target'].to_numpy()
    X_inner_validation = source_features[inner_validation_mask.values]
    inner_validation_metadata = source_images.loc[
        inner_validation_mask
    ].copy().reset_index(drop=True)

    best_c = None
    best_validation_auc = -np.inf
    for c_value in LOGISTIC_C_GRID:
        candidate = LogisticRegression(
            C=c_value,
            max_iter=5000,
            class_weight='balanced',
            random_state=SEED + fold,
        )
        candidate.fit(X_inner_train, y_inner_train)
        validation_probability = candidate.predict_proba(
            X_inner_validation
        )[:, 1]
        validation_predictions = inner_validation_metadata.copy()
        validation_predictions['probability'] = validation_probability
        validation_auc = case_level_auc(
            validation_predictions,
            'probability',
        )
        if validation_auc > best_validation_auc:
            best_validation_auc = validation_auc
            best_c = c_value

    X_development = source_features[development_mask.values]
    y_development = source_images.loc[development_mask, 'target'].to_numpy()
    final_model = LogisticRegression(
        C=best_c,
        max_iter=5000,
        class_weight='balanced',
        random_state=SEED + fold,
    )
    final_model.fit(X_development, y_development)
    joblib.dump(
        final_model,
        DIRS['models'] / f'fold_{fold}_phikon_linear_probe.joblib',
    )

    benign_prototype = X_development[y_development == 0].mean(axis=0)
    malignant_prototype = X_development[y_development == 1].mean(axis=0)
    benign_prototype /= np.clip(
        np.linalg.norm(benign_prototype),
        1e-12,
        None,
    )
    malignant_prototype /= np.clip(
        np.linalg.norm(malignant_prototype),
        1e-12,
        None,
    )

    inner_validation_support = cosine_support_score(
        X_inner_validation,
        benign_prototype,
        malignant_prototype,
    )
    support_threshold = float(
        np.quantile(inner_validation_support, SOURCE_SUPPORT_QUANTILE)
    )

    X_test = source_features[test_mask.values]
    source_test_metadata = source_images.loc[
        test_mask
    ].copy().reset_index(drop=True)
    source_test_probability = final_model.predict_proba(X_test)[:, 1]
    source_test_support = cosine_support_score(
        X_test,
        benign_prototype,
        malignant_prototype,
    )

    for row_index, row in source_test_metadata.iterrows():
        source_oof_rows.append({
            **row.to_dict(),
            'fold': fold,
            'probability': float(source_test_probability[row_index]),
            'support_score': float(source_test_support[row_index]),
            'support_threshold': support_threshold,
            'supported': bool(
                source_test_support[row_index] >= support_threshold
            ),
        })

    external_probability = final_model.predict_proba(external_features)[:, 1]
    external_support = cosine_support_score(
        external_features,
        benign_prototype,
        malignant_prototype,
    )

    for row_index, row in external_images.iterrows():
        external_fold_rows.append({
            **row.to_dict(),
            'fold': fold,
            'probability': float(external_probability[row_index]),
            'support_score': float(external_support[row_index]),
            'support_threshold': support_threshold,
            'supported': bool(external_support[row_index] >= support_threshold),
        })

    fold_model_rows.append({
        'fold': fold,
        'selected_C': float(best_c),
        'inner_validation_case_auc': float(best_validation_auc),
        'source_support_threshold': support_threshold,
        'development_images': int(development_mask.sum()),
        'test_images': int(test_mask.sum()),
    })
    fold_support_rows.append({
        'fold': fold,
        'validation_support_mean': float(inner_validation_support.mean()),
        'validation_support_std': float(inner_validation_support.std()),
        'validation_support_quantile': support_threshold,
    })

source_oof = pd.DataFrame(source_oof_rows)
external_fold_predictions = pd.DataFrame(external_fold_rows)
fold_models = pd.DataFrame(fold_model_rows)
fold_support = pd.DataFrame(fold_support_rows)

# -----------------------------------------------------------------------------
# Internal source performance
# -----------------------------------------------------------------------------

source_image_metrics = calculate_metrics(
    source_oof['target'],
    source_oof['probability'],
)
source_case_predictions = (
    source_oof.groupby(['case_id', 'target', 'binary_label'])
    .agg(
        probability=('probability', 'mean'),
        support_score=('support_score', 'mean'),
        images=('image_uid', 'size'),
        supported_fraction=('supported', 'mean'),
    )
    .reset_index()
)
source_case_metrics = calculate_metrics(
    source_case_predictions['target'],
    source_case_predictions['probability'],
)

print('SOURCE IMAGE METRICS')
print(json.dumps(source_image_metrics, indent=2))
print('SOURCE CASE METRICS')
print(json.dumps(source_case_metrics, indent=2))

source_oof.to_csv(
    DIRS['predictions'] / 'breakhis40_source_oof_predictions.csv',
    index=False,
)
source_case_predictions.to_csv(
    DIRS['predictions'] / 'breakhis40_source_case_predictions.csv',
    index=False,
)

# -----------------------------------------------------------------------------
# External committee, support matching, and abstention
# -----------------------------------------------------------------------------

external_committee = (
    external_fold_predictions.groupby(
        [
            'image_uid',
            'file_name',
            'path',
            'target',
            'binary_label',
            'native_label',
        ]
    )
    .agg(
        probability=('probability', 'mean'),
        probability_std=('probability', 'std'),
        support_score=('support_score', 'mean'),
        support_vote=('supported', 'mean'),
    )
    .reset_index()
)
external_committee['source_supported'] = (
    external_committee['support_vote'] >= MIN_SUPPORT_VOTE
)
external_committee.to_csv(
    DIRS['predictions'] / 'bach_scale_safe_committee_predictions.csv',
    index=False,
)

phase05_prediction_path = (
    PHASE05_ROOT / 'predictions' / 'bach_external_predictions.csv'
)
if not phase05_prediction_path.exists():
    raise FileNotFoundError('Phase 05 BACH predictions were not found.')
phase05_predictions = pd.read_csv(phase05_prediction_path)
comparison = external_committee.merge(
    phase05_predictions[['file_name', 'imagenet_views', 'mcrf_views']],
    on='file_name',
    how='inner',
)
if len(comparison) != 400:
    raise ValueError('Expected 400 aligned BACH predictions.')

comparison.to_csv(
    DIRS['predictions'] / 'bach_scale_safe_vs_phase05.csv',
    index=False,
)

evaluation_tasks = {
    'Full_400_Extended_Binary': comparison.index,
    'SupportMatched_Benign_vs_Invasive': comparison[
        comparison['native_label'].isin(['Benign', 'Invasive'])
    ].index,
}
method_columns = {
    'Phase05_ImageNet_MultiView': 'imagenet_views',
    'Phase05_MCRF_MultiView': 'mcrf_views',
    'SCALE_SAFE_PhikonV2': 'probability',
}

external_metric_rows = []
for task_name, indices in evaluation_tasks.items():
    task_df = comparison.loc[indices].copy()
    for method, column in method_columns.items():
        external_metric_rows.append({
            'task': task_name,
            'method': method,
            'images': int(len(task_df)),
            **calculate_metrics(task_df['target'], task_df[column]),
        })
external_metrics = pd.DataFrame(external_metric_rows).sort_values(
    ['task', 'roc_auc'],
    ascending=[True, False],
)
print(external_metrics)

abstention_rows = []
for task_name, indices in evaluation_tasks.items():
    task_df = comparison.loc[indices].copy()
    retained = task_df[task_df['source_supported']].copy()
    if len(retained) > 0 and retained['target'].nunique() == 2:
        metrics = calculate_metrics(retained['target'], retained['probability'])
    else:
        metrics = {
            'accuracy': np.nan,
            'balanced_accuracy': np.nan,
            'precision': np.nan,
            'recall': np.nan,
            'f1': np.nan,
            'roc_auc': np.nan,
            'auprc': np.nan,
            'brier': np.nan,
        }
    abstention_rows.append({
        'task': task_name,
        'method': 'SCALE_SAFE_SourceDefinedAbstention',
        'total_images': int(len(task_df)),
        'retained_images': int(len(retained)),
        'coverage': float(len(retained) / len(task_df)),
        **metrics,
    })
abstention_metrics = pd.DataFrame(abstention_rows)

native_behavior = (
    comparison.groupby('native_label')
    .agg(
        images=('file_name', 'size'),
        mean_probability=('probability', 'mean'),
        median_probability=('probability', 'median'),
        mean_support_score=('support_score', 'mean'),
        median_support_score=('support_score', 'median'),
        supported_fraction=('source_supported', 'mean'),
        mean_fold_disagreement=('probability_std', 'mean'),
    )
    .reset_index()
)

# Retrospective boundary audit only; labels do not define support.
comparison['boundary_class'] = comparison['native_label'].isin(
    ['Normal', 'InSitu']
).astype(int)
boundary_audit = pd.DataFrame([{
    'boundary_definition': 'Normal_or_InSitu',
    'known_support_definition': 'Benign_or_Invasive',
    'ood_roc_auc': float(
        roc_auc_score(
            comparison['boundary_class'],
            -comparison['support_score'],
        )
    ),
    'ood_auprc': float(
        average_precision_score(
            comparison['boundary_class'],
            -comparison['support_score'],
        )
    ),
}])

# -----------------------------------------------------------------------------
# Paired bootstrap analysis
# -----------------------------------------------------------------------------

rng = np.random.default_rng(SEED)
bootstrap_rows = []
for task_name, indices in evaluation_tasks.items():
    task_df = comparison.loc[indices].reset_index(drop=True)
    for baseline_name, baseline_column in {
        'Phase05_ImageNet_MultiView': 'imagenet_views',
        'Phase05_MCRF_MultiView': 'mcrf_views',
    }.items():
        for bootstrap_id in range(BOOTSTRAP_ITERATIONS):
            sampled_indices = rng.integers(
                0,
                len(task_df),
                size=len(task_df),
            )
            sample = task_df.iloc[sampled_indices]
            if sample['target'].nunique() < 2:
                continue
            baseline_metrics = calculate_metrics(
                sample['target'],
                sample[baseline_column],
            )
            scale_safe_metrics = calculate_metrics(
                sample['target'],
                sample['probability'],
            )
            for metric in baseline_metrics:
                difference = (
                    scale_safe_metrics[metric]
                    - baseline_metrics[metric]
                )
                if metric == 'brier':
                    difference = -difference
                bootstrap_rows.append({
                    'task': task_name,
                    'baseline': baseline_name,
                    'bootstrap_id': bootstrap_id,
                    'metric': metric,
                    'scale_safe_improvement': difference,
                })

paired_bootstrap = pd.DataFrame(bootstrap_rows)
paired_bootstrap_summary = (
    paired_bootstrap.groupby(['task', 'baseline', 'metric'])
    .agg(
        mean_improvement=('scale_safe_improvement', 'mean'),
        ci_lower=(
            'scale_safe_improvement',
            lambda values: np.quantile(values, 0.025),
        ),
        ci_upper=(
            'scale_safe_improvement',
            lambda values: np.quantile(values, 0.975),
        ),
        probability_improvement=(
            'scale_safe_improvement',
            lambda values: (values > 0).mean(),
        ),
    )
    .reset_index()
)

# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

combined_features = np.vstack([source_features, external_features])
combined_labels = pd.concat([
    pd.DataFrame({
        'dataset': 'BreakHis40',
        'display_label': source_images['binary_label'].to_numpy(),
    }),
    pd.DataFrame({
        'dataset': 'BACH',
        'display_label': external_images['native_label'].to_numpy(),
    }),
], ignore_index=True)

pca = PCA(n_components=2, random_state=SEED)
coordinates = pca.fit_transform(combined_features)
combined_labels['PC1'] = coordinates[:, 0]
combined_labels['PC2'] = coordinates[:, 1]

plt.figure(figsize=(10, 8))
for (dataset_name, display_label), group in combined_labels.groupby(
    ['dataset', 'display_label']
):
    plt.scatter(
        group['PC1'],
        group['PC2'],
        alpha=0.55,
        s=24,
        label=f'{dataset_name}: {display_label}',
    )
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Phikon-v2 embedding-space domain and taxonomy audit')
plt.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(
    DIRS['embedding_space'] / 'phikon_embedding_pca.png',
    dpi=180,
    bbox_inches='tight',
)
plt.show()
combined_labels.to_csv(
    DIRS['reports'] / 'embedding_pca_coordinates.csv',
    index=False,
)

plt.figure(figsize=(9, 6))
support_groups = []
support_labels = []
for native_label, group in comparison.groupby('native_label'):
    support_groups.append(group['support_score'].values)
    support_labels.append(native_label)
plt.boxplot(support_groups, tick_labels=support_labels)
plt.ylabel('Source-prototype support score')
plt.title('BACH native classes relative to BreakHis source support')
plt.tight_layout()
plt.savefig(
    DIRS['support'] / 'native_class_support_scores.png',
    dpi=180,
    bbox_inches='tight',
)
plt.show()


def support_montage(dataframe, title, output_path, n=20):
    examples = dataframe.head(n).reset_index(drop=True)
    if len(examples) == 0:
        print('No examples:', title)
        return
    columns = 4
    rows = int(np.ceil(len(examples) / columns))
    plt.figure(figsize=(16, 4.5 * rows))
    for index, row in examples.iterrows():
        image = Image.open(row['path']).convert('RGB')
        plt.subplot(rows, columns, index + 1)
        plt.imshow(image)
        plt.axis('off')
        plt.title(
            f"{row['native_label']}\n"
            f"p(malignant)={row['probability']:.3f}\n"
            f"support={row['support_score']:.3f}\n"
            f"vote={row['support_vote']:.2f}"
        )
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.show()


support_montage(
    comparison.sort_values('support_score', ascending=False),
    'Highest source-supported BACH images',
    DIRS['support'] / 'highest_supported_images.png',
)
support_montage(
    comparison.sort_values('support_score', ascending=True),
    'Lowest source-supported BACH images',
    DIRS['support'] / 'lowest_supported_images.png',
)

comparison['scale_safe_prediction'] = (
    comparison['probability'] >= 0.5
).astype(int)
comparison['scale_safe_correct'] = (
    comparison['scale_safe_prediction'] == comparison['target']
)
comparison['scale_safe_confidence'] = np.maximum(
    comparison['probability'],
    1 - comparison['probability'],
)
error_summary = (
    comparison.groupby(['native_label', 'source_supported'])
    .agg(
        images=('file_name', 'size'),
        accuracy=('scale_safe_correct', 'mean'),
        mean_confidence=('scale_safe_confidence', 'mean'),
        mean_support=('support_score', 'mean'),
    )
    .reset_index()
)
high_confidence_errors = comparison[
    ~comparison['scale_safe_correct']
].sort_values('scale_safe_confidence', ascending=False)
support_montage(
    high_confidence_errors,
    'SCALE-SAFE high-confidence external errors',
    DIRS['errors'] / 'high_confidence_errors.png',
)


def calibration_table(targets, probabilities, bins=10):
    dataframe = pd.DataFrame({
        'target': np.asarray(targets),
        'probability': np.asarray(probabilities),
    })
    dataframe['bin'] = pd.cut(
        dataframe['probability'],
        bins=np.linspace(0, 1, bins + 1),
        include_lowest=True,
        duplicates='drop',
    )
    return (
        dataframe.groupby('bin', observed=True)
        .agg(
            mean_probability=('probability', 'mean'),
            observed_fraction=('target', 'mean'),
            count=('target', 'size'),
        )
        .reset_index()
    )


plt.figure(figsize=(7, 7))
for method, column in method_columns.items():
    table = calibration_table(comparison['target'], comparison[column])
    plt.plot(
        table['mean_probability'],
        table['observed_fraction'],
        marker='o',
        label=method,
    )
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect calibration')
plt.xlabel('Mean predicted probability')
plt.ylabel('Observed malignant fraction')
plt.title('BACH external calibration')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(
    DIRS['calibration'] / 'bach_scale_safe_calibration.png',
    dpi=180,
    bbox_inches='tight',
)
plt.show()

# -----------------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------------

fold_models.to_csv(
    DIRS['reports'] / 'fold_model_selection.csv',
    index=False,
)
fold_support.to_csv(
    DIRS['reports'] / 'fold_support_thresholds.csv',
    index=False,
)
external_fold_predictions.to_csv(
    DIRS['predictions'] / 'bach_fold_predictions.csv',
    index=False,
)
external_metrics.to_csv(
    DIRS['reports'] / 'scale_safe_external_metrics.csv',
    index=False,
)
abstention_metrics.to_csv(
    DIRS['reports'] / 'source_defined_abstention_metrics.csv',
    index=False,
)
native_behavior.to_csv(
    DIRS['reports'] / 'bach_native_class_support_behavior.csv',
    index=False,
)
boundary_audit.to_csv(
    DIRS['reports'] / 'boundary_class_detection.csv',
    index=False,
)
paired_bootstrap_summary.to_csv(
    DIRS['reports'] / 'scale_safe_paired_bootstrap.csv',
    index=False,
)
error_summary.to_csv(
    DIRS['reports'] / 'native_class_error_decomposition.csv',
    index=False,
)
comparison.to_csv(
    DIRS['predictions'] / 'final_external_predictions.csv',
    index=False,
)

excel_path = (
    DIRS['reports']
    / 'Phase_07_SCALE_SAFE_Foundation_Validation_Report.xlsx'
)
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    pd.DataFrame([
        {'level': 'source_image', **source_image_metrics},
        {'level': 'source_case', **source_case_metrics},
    ]).to_excel(writer, sheet_name='source_metrics', index=False)
    external_metrics.to_excel(writer, sheet_name='external_metrics', index=False)
    abstention_metrics.to_excel(writer, sheet_name='abstention', index=False)
    native_behavior.to_excel(writer, sheet_name='native_behavior', index=False)
    boundary_audit.to_excel(writer, sheet_name='boundary_detection', index=False)
    paired_bootstrap_summary.to_excel(
        writer,
        sheet_name='paired_bootstrap',
        index=False,
    )
    fold_models.to_excel(writer, sheet_name='fold_models', index=False)
    fold_support.to_excel(writer, sheet_name='support_thresholds', index=False)
    error_summary.to_excel(
        writer,
        sheet_name='error_decomposition',
        index=False,
    )
    comparison.to_excel(
        writer,
        sheet_name='external_predictions',
        index=False,
    )

support_matched_result = external_metrics[
    (external_metrics['task'] == 'SupportMatched_Benign_vs_Invasive')
    & (external_metrics['method'] == 'SCALE_SAFE_PhikonV2')
].iloc[0].to_dict()
full_result = external_metrics[
    (external_metrics['task'] == 'Full_400_Extended_Binary')
    & (external_metrics['method'] == 'SCALE_SAFE_PhikonV2')
].iloc[0].to_dict()

summary = {
    'phase': 'Phase_07_SCALE_SAFE_Foundation_Validation',
    'framework': (
        'Scale-Aligned Pathology Foundation Features with '
        'Source-Support-Aware External Evaluation'
    ),
    'framework_status': (
        'candidate methodology and diagnostic framework; '
        'not a final novelty claim'
    ),
    'foundation_model': FOUNDATION_MODEL,
    'foundation_model_frozen': True,
    'source_dataset': 'BreakHis 40x only',
    'source_scale_policy': 'fixed 0.5 downsampling as approximate 20x',
    'external_dataset': 'Official BACH microscopy at 20x',
    'source_cases': int(source_images['case_id'].nunique()),
    'source_images': int(len(source_images)),
    'external_images': int(len(external_images)),
    'source_image_metrics': {
        key: float(value)
        for key, value in source_image_metrics.items()
    },
    'source_case_metrics': {
        key: float(value)
        for key, value in source_case_metrics.items()
    },
    'support_matched_external_result': {
        key: (
            int(value)
            if key == 'images'
            else float(value)
            if isinstance(value, (int, float, np.number))
            else value
        )
        for key, value in support_matched_result.items()
    },
    'full_extended_external_result': {
        key: (
            int(value)
            if key == 'images'
            else float(value)
            if isinstance(value, (int, float, np.number))
            else value
        )
        for key, value in full_result.items()
    },
    'boundary_detection': boundary_audit.iloc[0].to_dict(),
    'source_support_policy': {
        'validation_quantile': SOURCE_SUPPORT_QUANTILE,
        'minimum_fold_vote': MIN_SUPPORT_VOTE,
    },
    'scientific_interpretation': [
        (
            'Support-matched Benign-versus-Invasive performance estimates '
            'transfer under more comparable label support.'
        ),
        (
            'The full 400-image task additionally measures label-space '
            'extension to Normal and In Situ.'
        ),
        (
            'Normal and In Situ support scores are evaluated retrospectively '
            'but never define the source support threshold.'
        ),
        (
            'The BreakHis 40x-to-20x conversion is approximate rather than '
            'exact physical resampling.'
        ),
        (
            'BRACS remains necessary for patient-aware hierarchical lesion '
            'learning and final validation.'
        ),
    ],
}

summary_path = PHASE_ROOT / 'phase_summary.json'
summary_path.write_text(json.dumps(summary, indent=2))

(PHASE_ROOT / 'README.txt').write_text(
    'Phase 07 evaluates SCALE-SAFE using a frozen Phikon-v2 pathology '
    'foundation encoder.\n'
    'BreakHis 40x images are downsampled by a fixed factor of two as an '
    'approximate 20x source view.\n'
    'BACH is evaluated as both a support-matched Benign-vs-Invasive task '
    'and the full extended binary task.\n'
    'No BACH image or label is used for source model fitting, regularization '
    'selection, or support-threshold selection.\n'
)

print(json.dumps(summary, indent=2))
print('Phase folder:', PHASE_ROOT)
print('Excel report:', excel_path)
