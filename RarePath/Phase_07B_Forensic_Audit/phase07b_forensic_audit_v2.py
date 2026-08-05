from google.colab import drive

drive.mount('/content/drive')

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    brier_score_loss,
)

PROJECT_ROOT = Path('/content/drive/MyDrive/RarePath_BreakHis_Project')
PHASE05_ROOT = PROJECT_ROOT / 'Phase_05_BACH_External_Validation'
PHASE07_ROOT = PROJECT_ROOT / 'Phase_07_SCALE_SAFE_Foundation_Validation'
PHASE_ROOT = PROJECT_ROOT / 'Phase_07B_SCALE_SAFE_Forensic_Audit_v2'
REPORTS = PHASE_ROOT / 'reports'
FIGURES = PHASE_ROOT / 'figures'
REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

FOLD_PATH = PHASE07_ROOT / 'predictions' / 'bach_fold_predictions.csv'
FINAL_PATH = PHASE07_ROOT / 'predictions' / 'final_external_predictions.csv'
PHASE05_PATH = PHASE05_ROOT / 'predictions' / 'bach_external_predictions.csv'

for path in [FOLD_PATH, FINAL_PATH, PHASE05_PATH]:
    if not path.exists():
        raise FileNotFoundError(path)

fold = pd.read_csv(FOLD_PATH)
final = pd.read_csv(FINAL_PATH)
phase05 = pd.read_csv(PHASE05_PATH)

print('Fold predictions:', fold.shape)
print('Final predictions:', final.shape)
print('Phase 05 predictions:', phase05.shape)
print('Final columns:', final.columns.tolist())


def identify_column(columns, candidates, required=True):
    for candidate in candidates:
        if candidate in columns:
            return candidate
    if required:
        raise KeyError(f'None of these columns were found: {candidates}')
    return None


def resolve_prefixed_column(columns, base_name):
    candidates = [
        base_name,
        f'{base_name}_x',
        f'{base_name}_y',
        f'{base_name}_final',
        f'{base_name}_phase05',
    ]
    return identify_column(columns, candidates)


def audit_metrics(dataframe, target, probability):
    y = dataframe[target].to_numpy()
    p = dataframe[probability].to_numpy()
    if len(dataframe) == 0:
        raise ValueError('The requested audit subset is empty.')
    if np.unique(y).size < 2:
        raise ValueError('The requested audit subset contains only one target class.')
    pred = (p >= 0.5).astype(int)
    return {
        'images': int(len(dataframe)),
        'auc_original': float(roc_auc_score(y, p)),
        'auc_reversed': float(roc_auc_score(y, 1.0 - p)),
        'auprc_original': float(average_precision_score(y, p)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'brier': float(brier_score_loss(y, p)),
        'mean_probability': float(np.mean(p)),
    }


target_col = identify_column(final.columns, ['target', 'label', 'binary_target'])
prob_col = identify_column(final.columns, ['probability', 'scale_safe_probability', 'mssc_probability'])
native_col = identify_column(final.columns, ['native_label', 'class_name', 'bach_label'])
file_col = identify_column(final.columns, ['file_name', 'filename'])

fold_target_col = identify_column(fold.columns, ['target', 'label', 'binary_target'])
fold_prob_col = identify_column(fold.columns, ['probability', 'scale_safe_probability', 'mssc_probability'])
fold_native_col = identify_column(fold.columns, ['native_label', 'class_name', 'bach_label'])
fold_id_col = identify_column(fold.columns, ['fold', 'outer_fold'])
fold_file_col = identify_column(fold.columns, ['file_name', 'filename'])

assert final[target_col].isin([0, 1]).all(), 'Final targets are not binary.'
assert fold[fold_target_col].isin([0, 1]).all(), 'Fold targets are not binary.'
assert final[prob_col].between(0, 1).all(), 'Final probabilities are outside [0, 1].'
assert fold[fold_prob_col].between(0, 1).all(), 'Fold probabilities are outside [0, 1].'

expected_targets = {'Normal': 0, 'Benign': 0, 'InSitu': 1, 'Invasive': 1}
mapping_audit = (
    final.groupby(native_col)[target_col]
    .agg(['min', 'max', 'nunique', 'count'])
    .reset_index()
)
mapping_audit['expected_target'] = mapping_audit[native_col].map(expected_targets)
mapping_audit['mapping_correct'] = (
    (mapping_audit['nunique'] == 1)
    & (mapping_audit['min'] == mapping_audit['expected_target'])
)
display(mapping_audit)
if not mapping_audit['mapping_correct'].all():
    raise ValueError('BACH native-to-binary target mapping is inconsistent.')

# Overall Phase 07 audit.
task_masks = {
    'Full_400_Extended_Binary': pd.Series(True, index=final.index),
    'SupportMatched_Benign_vs_Invasive': final[native_col].isin(['Benign', 'Invasive']),
}
overall_rows = []
for task, mask in task_masks.items():
    overall_rows.append({
        'task': task,
        **audit_metrics(final.loc[mask], target_col, prob_col),
    })
overall_audit = pd.DataFrame(overall_rows)
display(overall_audit)

# Per-fold directionality.
fold_rows = []
for task in ['Full_400_Extended_Binary', 'SupportMatched_Benign_vs_Invasive']:
    for fold_id, group in fold.groupby(fold_id_col):
        if task == 'SupportMatched_Benign_vs_Invasive':
            group = group[group[fold_native_col].isin(['Benign', 'Invasive'])]
        fold_rows.append({
            'task': task,
            'fold': int(fold_id),
            **audit_metrics(group, fold_target_col, fold_prob_col),
        })
fold_audit = pd.DataFrame(fold_rows)
display(fold_audit)

inversion_summary = (
    fold_audit.groupby('task')
    .agg(
        folds=('fold', 'nunique'),
        mean_original_auc=('auc_original', 'mean'),
        min_original_auc=('auc_original', 'min'),
        max_original_auc=('auc_original', 'max'),
        folds_below_half=('auc_original', lambda values: int((values < 0.5).sum())),
        mean_reversed_auc=('auc_reversed', 'mean'),
    )
    .reset_index()
)
display(inversion_summary)

# Native-class probability behavior.
native_behavior = (
    final.groupby(native_col)
    .agg(
        images=(file_col, 'size'),
        target=(target_col, 'first'),
        mean_probability=(prob_col, 'mean'),
        median_probability=(prob_col, 'median'),
        std_probability=(prob_col, 'std'),
        predicted_malignant_fraction=(prob_col, lambda values: float((values >= 0.5).mean())),
    )
    .reset_index()
)
display(native_behavior)

ordered_labels = ['Normal', 'Benign', 'InSitu', 'Invasive']
plot_df = native_behavior.set_index(native_col).reindex(ordered_labels)
plt.figure(figsize=(8, 5))
plt.plot(plot_df.index, plot_df['mean_probability'], marker='o')
plt.axhline(0.5, linestyle='--')
plt.ylabel('Mean predicted malignant probability')
plt.title('Phase 07 probability direction across BACH native classes')
plt.tight_layout()
plt.savefig(FIGURES / 'native_class_probability_direction.png', dpi=180, bbox_inches='tight')
plt.show()

# Corrected baseline alignment.
# final_external_predictions.csv may already contain the Phase 05 baseline columns.
comparison = final.copy()
phase05_file_col = identify_column(phase05.columns, ['file_name', 'filename'])

for baseline_column in ['imagenet_views', 'mcrf_views']:
    if baseline_column not in comparison.columns:
        baseline_source = phase05[[phase05_file_col, baseline_column]].copy()
        if phase05_file_col == file_col:
            comparison = comparison.merge(
                baseline_source,
                on=file_col,
                how='inner',
                validate='one_to_one',
            )
        else:
            comparison = comparison.merge(
                baseline_source,
                left_on=file_col,
                right_on=phase05_file_col,
                how='inner',
                validate='one_to_one',
            )
            comparison = comparison.drop(columns=[phase05_file_col])

# Handle any suffixes left by an earlier or externally modified file.
imagenet_col = resolve_prefixed_column(comparison.columns, 'imagenet_views')
mcrf_col = resolve_prefixed_column(comparison.columns, 'mcrf_views')
comparison_target_col = resolve_prefixed_column(comparison.columns, target_col)
comparison_native_col = resolve_prefixed_column(comparison.columns, native_col)
comparison_prob_col = resolve_prefixed_column(comparison.columns, prob_col)

assert len(comparison) == 400, f'Expected 400 aligned images, found {len(comparison)}.'
print('Resolved comparison columns:')
print('target:', comparison_target_col)
print('native:', comparison_native_col)
print('Phase 07 probability:', comparison_prob_col)
print('ImageNet baseline:', imagenet_col)
print('MCRF baseline:', mcrf_col)

comparison_rows = []
comparison_masks = {
    'Full_400_Extended_Binary': pd.Series(True, index=comparison.index),
    'SupportMatched_Benign_vs_Invasive': comparison[comparison_native_col].isin(['Benign', 'Invasive']),
}
comparison_methods = {
    'Phase05_ImageNet_MultiView': imagenet_col,
    'Phase05_MCRF_MultiView': mcrf_col,
    'Phase07_SCALE_SAFE': comparison_prob_col,
}
for task, mask in comparison_masks.items():
    subset = comparison.loc[mask]
    for method, column in comparison_methods.items():
        comparison_rows.append({
            'task': task,
            'method': method,
            **audit_metrics(subset, comparison_target_col, column),
        })
baseline_comparison = pd.DataFrame(comparison_rows)
display(
    baseline_comparison.sort_values(
        ['task', 'auc_original'],
        ascending=[True, False],
    )
)

all_folds_inverted_full = bool(
    (
        fold_audit.loc[
            fold_audit['task'] == 'Full_400_Extended_Binary',
            'auc_original',
        ] < 0.5
    ).all()
)
all_folds_inverted_support = bool(
    (
        fold_audit.loc[
            fold_audit['task'] == 'SupportMatched_Benign_vs_Invasive',
            'auc_original',
        ] < 0.5
    ).all()
)

means = native_behavior.set_index(native_col)['mean_probability'].to_dict()
decision = {
    'phase': 'Phase_07B_SCALE_SAFE_Forensic_Audit_v2',
    'error_fixed': (
        'Avoided duplicate Phase 05 baseline merge and resolved any pandas suffixes.'
    ),
    'all_folds_inverted_full_task': all_folds_inverted_full,
    'all_folds_inverted_support_matched_task': all_folds_inverted_support,
    'native_class_mean_probabilities': {
        label: float(means[label]) for label in ordered_labels
    },
    'scientific_rule': (
        'Reversed AUC is diagnostic only. Probabilities are not flipped to improve performance.'
    ),
}

if all_folds_inverted_support:
    decision['next_action'] = (
        'Systematic external inversion detected. Proceed to a relative-field-of-view '
        'representation audit without the artificial 40x-to-20x conversion.'
    )
else:
    decision['next_action'] = (
        'External inversion is not consistent across folds. Preserve Phase 07 as a '
        'negative result and prioritize BRACS hierarchical lesion learning.'
    )

mapping_audit.to_csv(REPORTS / 'target_mapping_audit.csv', index=False)
overall_audit.to_csv(REPORTS / 'overall_direction_audit.csv', index=False)
fold_audit.to_csv(REPORTS / 'fold_direction_audit.csv', index=False)
inversion_summary.to_csv(REPORTS / 'inversion_summary.csv', index=False)
native_behavior.to_csv(REPORTS / 'native_class_probability_behavior.csv', index=False)
baseline_comparison.to_csv(REPORTS / 'baseline_comparison.csv', index=False)
comparison.to_csv(REPORTS / 'aligned_prediction_audit.csv', index=False)

excel_path = REPORTS / 'Phase_07B_SCALE_SAFE_Forensic_Audit_v2.xlsx'
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    mapping_audit.to_excel(writer, sheet_name='target_mapping', index=False)
    overall_audit.to_excel(writer, sheet_name='overall_direction', index=False)
    fold_audit.to_excel(writer, sheet_name='fold_direction', index=False)
    inversion_summary.to_excel(writer, sheet_name='inversion_summary', index=False)
    native_behavior.to_excel(writer, sheet_name='native_behavior', index=False)
    baseline_comparison.to_excel(writer, sheet_name='baseline_comparison', index=False)

(PHASE_ROOT / 'phase_summary.json').write_text(json.dumps(decision, indent=2))
(PHASE_ROOT / 'README.txt').write_text(
    'Corrected Phase 07B forensic audit. The original notebook merged Phase 05 '
    'baseline columns even though they were already present in the Phase 07 final '
    'prediction file, causing pandas suffixes and a KeyError. This version avoids '
    'the duplicate merge and resolves canonical columns robustly.\n'
)

print(json.dumps(decision, indent=2))
print('Output folder:', PHASE_ROOT)
print('Excel report:', excel_path)
