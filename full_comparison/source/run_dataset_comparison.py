"""Reproducible, private-input dataset experiment. No raw rows in public outputs.

Use --help for paths. Dataset and software credits are in SOURCES_AND_CREDITS.md.
All choices below are fixed before computing model results.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from previous import MAP, classifier, features, key
from hybrid import fit_memory, group, hybrid_predict

SEED = 42
MITUL_CAP_PER_CATEGORY = 5000
VARIANTS = {
    'personal_only': {},
    'personal_current_synthetic': {'current': 1.0},
    'personal_mitul': {'mitul': 1.0},
    'personal_both_synthetic': {'current': 0.5, 'mitul': 0.5},
}
# Strict mapping: excluded labels are not inferred from merchant names.
MONEY_MAP = {
    'Amazon': 'Shopping & Supplies', 'Clothes': 'Shopping & Supplies',
    'Other Shopping': 'Shopping & Supplies', 'Home Improvement': 'Shopping & Supplies',
    'Bills': 'Housing & Bills', 'Mortgage': 'Housing & Bills',
    'Dine Out': 'Food & Dining', 'Groceries': 'Food & Dining',
    'Food Shopping': 'Food & Dining', 'Entertainment': 'Entertainment',
    'Fitness': 'Health & Wellness', 'Health': 'Health & Wellness',
    'Hotels': 'Travel & Lodging', 'Travel': 'Travel & Lodging',
    'Investment': 'Savings & Investments', 'Paycheck': 'Income',
    'Supplementary Income': 'Income',
}
MONEY_REASONS = {
    'Savings': 'Internal savings movements/round-ups; different inclusion policy from personal data.',
    'Cash': 'ATM withdrawal does not identify the eventual spending category.',
    'Others': 'Residual bucket; no sufficiently specific common definition.',
    'Services': 'Payments to individuals; purpose is unspecified.',
    'Services/Home Improvement': 'Mixed services and home improvement category.',
    'Insurance': 'Mixes health, vehicle and other insurance assigned differently in target taxonomy.',
    'Interest': 'Target distinguishes investment distributions; no agreed mapping for bank interest.',
    'Account transfer': 'Internal transfer; different inclusion policy.',
    'Rent': 'Workbook defines this as a deposit, rather than recurring rent.',
    'Safety Deposit Return': 'Deposit-return meaning/direction unclear.',
    'Travel Reimbursement': 'Reimbursement versus income/spending treatment not agreed.',
    'Purchase of uk.eg.org': 'Unspecified merchant-specific label.',
    '<MISSING>': 'No original category label.',
}
MITUL_MAP = {
    'Food & Dining': 'Food & Dining',
    'Shopping & Retail': 'Shopping & Supplies',
    'Entertainment & Recreation': 'Entertainment',
    'Healthcare & Medical': 'Health & Wellness',
    'Utilities & Services': 'Housing & Bills',
    'Charity & Donations': 'Gifts & Donations',
}
MITUL_REASONS = {
    'Financial Services': 'Mixes banking, insurance, investments and mortgage/tax transactions.',
    'Government & Legal': 'Mixes taxes, benefits, licensing, medical/emergency services and legal activity.',
    'Income': 'Mixes pay, dividends/capital gains, deposits and other inflows; target has separate investment labels.',
    'Transportation': 'Mixes airfare with ground transportation; target puts airfare under Travel & Lodging.',
}


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prep(frame):
    f = frame.copy().reset_index(drop=True)
    f['g'] = f.description.map(key)
    f['family'] = f.description.map(group)
    f['x'] = f.type.fillna('').str.lower().str.strip() + ' ' + f.g
    return f


def audit_inputs(args, out):
    r = pd.read_csv(args.personal)
    assert len(r) == 998, 'Expected the previously evaluated 998-row personal export.'
    assert not r[['description', 'type', 'main_category']].isna().any().any()
    r['y'] = r.main_category
    r = prep(r)
    raw_s = pd.read_csv(args.current)
    s = raw_s.assign(y=raw_s.category.map(MAP)).dropna(subset=['y']).copy()
    s['type'] = s.description.str.extract(r'^\[(debit|credit)\]', expand=False).fillna('')
    s = prep(s)
    s['main_category'] = s.y

    a = pd.read_parquet(args.mitul)
    raw_n = len(a)
    nulls = {k: int(v) for k, v in a.isna().sum().items()}
    exact_duplicate_n = int(a.duplicated().sum())
    all_counts = a.category.value_counts().to_dict()
    country_counts = a.country.value_counts().to_dict()
    # USA subset selected for the user's US-bank deployment, before seeing results.
    u = a[a.country.eq('USA')].drop_duplicates().copy()
    usa_unique_n = len(u)
    u['description'] = u.transaction_description.astype(str)
    u['y'] = u.category.map(MITUL_MAP)
    u = u.dropna(subset=['y']).copy()
    u['g'] = u.description.map(key)
    conflicts = u.groupby('g').y.nunique()
    conflicts = set(conflicts[conflicts.gt(1)].index)
    conflict_rows = int(u.g.isin(conflicts).sum())
    u = u[~u.g.isin(conflicts)]
    normalized_duplicate_n = int(u.duplicated(['g', 'y']).sum())
    u = u.drop_duplicates(['g', 'y']).sort_values(['category', 'g', 'description'])
    eligible_mitul = len(u)
    chosen = pd.concat([d.sample(n=min(MITUL_CAP_PER_CATEGORY, len(d)), random_state=SEED)
                        for _, d in u.groupby('category', sort=True)], ignore_index=True)
    # This source provides neither bank direction nor amount. Do not invent either.
    chosen['type'] = ''
    chosen['main_category'] = chosen.y
    m = prep(chosen)
    with zipfile.ZipFile(args.money) as z:
        candidates = [n for n in z.namelist() if n.endswith('.xlsx')]
        assert len(candidates) == 1
        with z.open(candidates[0]) as f:
            raw_w = pd.read_excel(f, sheet_name=0)
    w = raw_w.copy()
    w['original_category'] = w.Category.fillna('<MISSING>').astype(str).str.strip()
    w['description'] = w['Transaction Description'].fillna('').astype(str)
    debit = pd.to_numeric(w['Debit Amount'], errors='coerce').fillna(0)
    credit = pd.to_numeric(w['Credit Amount'], errors='coerce').fillna(0)
    valid_direction = (debit.gt(0) ^ credit.gt(0))
    w['type'] = np.where(credit.gt(0), 'credit', 'debit')
    w['y'] = w.original_category.map(MONEY_MAP)
    # Retail refunds use a different target convention (personal labels them Income).
    # Exclude conflicting directions instead of silently relabelling source truth.
    direction_conflict = w.y.notna() & valid_direction & (
        (w.y.eq('Income') & w.type.eq('debit')) |
        (~w.y.eq('Income') & w.type.eq('credit')))
    accepted = w.y.notna() & valid_direction & ~direction_conflict & w.description.str.strip().ne('')
    w['exclusion_reason'] = w.original_category.map(MONEY_REASONS).fillna('')
    w.loc[~valid_direction, 'exclusion_reason'] = 'Missing/ambiguous debit versus credit amount.'
    w.loc[direction_conflict, 'exclusion_reason'] = 'Direction conflicts with mapped income/spending convention.'
    w.loc[w.description.str.strip().eq(''), 'exclusion_reason'] = 'Missing description.'
    w['included'] = accepted
    w['main_category'] = w.y
    money = prep(w[accepted])
    assert not money.y.isna().any()
    money_overlap_g = int(money.g.isin(r.g).sum())
    money_overlap_family = int(money.family.isin(r.family).sum())
    all_g = set(r.g) | set(s.g)
    all_fam = set(r.family) | set(s.family)
    money['novel_description_vs_v3'] = ~money.g.isin(all_g)
    money['novel_family_vs_v3'] = ~money.family.isin(all_fam)

    mapping = []
    for c, n in w.original_category.value_counts().items():
        q = w[w.original_category.eq(c)]
        mapping.append({'dataset': 'MoneyData', 'source_category': c, 'target_category': MONEY_MAP.get(c, ''),
                        'raw_rows': int(n), 'included_rows': int(q.included.sum()),
                        'excluded_rows': int((~q.included).sum()),
                        'reason': MONEY_REASONS.get(c, 'Mapped using workbook definitions; incompatible directions excluded.')})
    for c, n in all_counts.items():
        mapping.append({'dataset': 'Mitul Shah', 'source_category': c, 'target_category': MITUL_MAP.get(c, ''),
                        'raw_rows': int(n), 'included_rows': int(m.category.eq(c).sum()),
                        'excluded_rows': None,
                        'reason': MITUL_REASONS.get(c, 'USA only; deduplicated; fixed cap 5,000 per original category; no direction provided.')})
    for c, n in raw_s.category.value_counts().items():
        mapping.append({'dataset': 'DoDataThings v2', 'source_category': c, 'target_category': MAP.get(c, ''),
                        'raw_rows': int(n), 'included_rows': int(s.category.eq(c).sum()),
                        'excluded_rows': int(n - s.category.eq(c).sum()),
                        'reason': 'Preserved V3 mapping.' if c in MAP else 'Ambiguous insurance coverage; preserved V3 exclusion.'})
    pd.DataFrame(mapping).to_csv(out / 'category_mapping.csv', index=False)
    exclusion_summary = w.loc[~w.included].groupby(['original_category', 'exclusion_reason'], dropna=False).size().reset_index(name='rows')
    exclusion_summary.to_csv(out / 'moneydata_exclusions.csv', index=False)
    # Row indices and hashes make the deterministic sample auditable without publishing text.
    pd.DataFrame({'description_sha256': m.description.map(lambda t: hashlib.sha256(t.encode()).hexdigest()),
                  'source_category': m.category, 'target_category': m.y}).to_csv(out / 'mitul_sample_manifest.csv', index=False)
    audit = {
        'personal': {'rows': len(r), 'normalized_description_groups': r.g.nunique(), 'merchant_family_groups': r.family.nunique(),
                     'category_counts': r.y.value_counts().to_dict()},
        'current_synthetic': {'raw_rows': len(raw_s), 'mapped_rows': len(s)},
        'mitul': {'raw_rows': raw_n, 'exact_duplicate_rows': exact_duplicate_n,
                  'exact_duplicate_fraction': exact_duplicate_n / raw_n, 'missing_values': nulls,
                  'country_counts': country_counts, 'category_counts': all_counts,
                  'usa_exact_unique_rows': usa_unique_n, 'conflicting_normalized_description_groups_removed': len(conflicts),
                  'conflicting_rows_removed': conflict_rows, 'additional_normalized_duplicates_removed': normalized_duplicate_n,
                  'eligible_normalized_unique_usa_mapped_rows': eligible_mitul, 'training_sample_rows': len(m),
                  'training_sample_category_counts': m.category.value_counts().to_dict(),
                  'direction': 'not provided; empty prefix; no amount supplied'},
        'moneydata': {'raw_rows': len(raw_w), 'mapped_included_rows': len(money), 'excluded_rows': int((~accepted).sum()),
                      'included_fraction': float(accepted.mean()), 'invalid_direction_rows': int((~valid_direction).sum()),
                      'mapped_direction_conflict_rows': int(direction_conflict.sum()),
                      'raw_exact_duplicates': int(raw_w.duplicated().sum()),
                      'mapped_normalized_description_groups': money.g.nunique(), 'mapped_merchant_family_groups': money.family.nunique(),
                      'category_counts': money.y.value_counts().to_dict(),
                      'rows_matching_personal_normalized_description': money_overlap_g,
                      'rows_matching_personal_merchant_family': money_overlap_family,
                      'novel_description_rows_vs_v3': int(money.novel_description_vs_v3.sum()),
                      'novel_family_rows_vs_v3': int(money.novel_family_vs_v3.sum()),
                      'anonymization_and_country': 'One external UK account history, not a representative sample of users.'},
        'input_files': {name: {'name': Path(p).name, 'bytes': Path(p).stat().st_size, 'sha256': sha256(p)}
                        for name, p in [('personal', args.personal), ('current_synthetic', args.current), ('mitul', args.mitul),
                                        ('moneydata_zip', args.money), ('frozen_v3', args.model)]},
        'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__, 'pandas': pd.__version__,
                     'numpy': np.__version__, 'joblib': joblib.__version__},
        'design': {'seed': SEED, 'variants_external_weight_relative_to_personal': VARIANTS,
                   'mitul_cap_per_original_category': MITUL_CAP_PER_CATEGORY,
                   'model_parameters': classifier().get_params(),
                   'tuning': 'None. V3 features and classifier fixed; no dataset weights selected using current results.',
                   'external_memory_policy': 'Personal merchant memory disabled for every MoneyData evaluation.',
                   'moneydata_training_policy': 'Never used for training, vocabulary fitting, weight selection, or memory.'}}
    dump(out / 'data_audit.json', audit)
    return r, {'current': s, 'mitul': m}, money, audit


def fit_variant(train, sources, variant):
    parts = [train]
    weights = [np.ones(len(train))]
    for name, ratio in VARIANTS[variant].items():
        d = sources[name]
        assert len(d) > 0
        parts.append(d)
        weights.append(np.full(len(d), ratio * len(train) / len(d)))
    all_rows = pd.concat(parts, ignore_index=True)
    weights = np.concatenate(weights)
    weights /= weights.mean()
    f = features()
    x = f.fit_transform(all_rows.x)
    m = classifier()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        m.fit(x, all_rows.y, sample_weight=weights)
    bundle = {'features': f, 'model': m, 'memory': fit_memory(train), 'configuration': variant}
    return bundle, [str(v.message) for v in caught]


def predict_frame(bundle, test, memory=True):
    if not memory:
        bundle = {**bundle, 'memory': {}}
    q = hybrid_predict(test[['description', 'type']], bundle)
    p = bundle['model'].predict(bundle['features'].transform(test.x))
    result = pd.DataFrame({'row_id': test.index, 'y': test.y.to_numpy(), 'ml': p,
                           'hybrid': q.suggested_main_category.to_numpy(), 'score': q.model_score.to_numpy(),
                           'source': q.prediction_source.to_numpy(), 'family': test.family.to_numpy()})
    return result


def score(y, p, labels=None):
    labels = sorted(set(y)) if labels is None else labels
    return {'accuracy': float(accuracy_score(y, p)),
            'macro_f1': float(f1_score(y, p, labels=labels, average='macro', zero_division=0)),
            'test_rows': len(y), 'observed_classes': len(set(y))}


def run_fold(task):
    name, i, train, test, sources, out_path = task
    out = Path(out_path)
    grouping = 'family' if name == 'merchant_grouped' else 'g'
    if name != 'chronological':
        assert not set(train[grouping]) & set(test[grouping])
    filtered = {}
    for source_name, rows in sources.items():
        keep = ~rows.g.isin(test.g)
        if name == 'merchant_grouped':
            keep &= ~rows.family.isin(test.family)
        filtered[source_name] = rows[keep]
        assert not set(filtered[source_name].g) & set(test.g)
        if name == 'merchant_grouped':
            assert not set(filtered[source_name].family) & set(test.family)
    results = []
    for variant in VARIANTS:
        started = time.time()
        bundle, caught = fit_variant(train, filtered, variant)
        pred = predict_frame(bundle, test)
        pred['variant'] = variant
        pred['evaluation'] = name
        pred['fold'] = i
        path = out / f'checkpoint_{name}_{i}_{variant}.pkl'
        # Private intermediate checkpoint, not included in deliverables.
        pred.to_pickle(path)
        info = {'evaluation': name, 'fold': i, 'variant': variant,
                'personal_train_rows': len(train), 'personal_test_rows': len(test),
                'current_synthetic_rows_available': len(filtered['current']),
                'mitul_rows_available': len(filtered['mitul']), 'warnings': caught,
                'elapsed_seconds': round(time.time() - started, 2),
                'ml': score(pred.y, pred.ml), 'hybrid': score(pred.y, pred.hybrid),
                'prediction_checkpoint': path.name}
        dump(out / f'checkpoint_{name}_{i}_{variant}.json', info)
        print(name, 'fold', i, variant, 'ML', round(info['ml']['macro_f1'], 4),
              'hybrid', round(info['hybrid']['macro_f1'], 4), 'seconds', info['elapsed_seconds'], flush=True)
        results.append(info)
    return results


def write_metrics(frame, evaluation, variant, component, perclass, confusion, scores):
    labels = sorted(frame.y.unique())
    scores.append({'evaluation': evaluation, 'variant': variant, 'component': component, **score(frame.y, frame[component], labels)})
    report = classification_report(frame.y, frame[component], labels=labels, output_dict=True, zero_division=0)
    for label in labels:
        perclass.append({'evaluation': evaluation, 'variant': variant, 'component': component,
                         'category': label, **report[label]})
    # Include any predictions outside true-label support as columns.
    union = sorted(set(frame.y) | set(frame[component]))
    cm = confusion_matrix(frame.y, frame[component], labels=union)
    for a, label in enumerate(union):
        for b, predicted in enumerate(union):
            if cm[a, b]:
                confusion.append({'evaluation': evaluation, 'variant': variant, 'component': component,
                                  'actual': label, 'predicted': predicted, 'rows': int(cm[a, b])})


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    r, sources, money, audit = audit_inputs(args, out)
    tasks = []
    manifest = []
    for name, grouping in [('description_grouped', 'g'), ('merchant_grouped', 'family')]:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        for i, (tr, te) in enumerate(cv.split(r, r.y, r[grouping]), 1):
            tasks.append((name, i, r.iloc[tr], r.iloc[te], sources, str(out)))
            manifest.extend({'evaluation': name, 'fold': i, 'test_row_id': int(j)} for j in te)
    dates = pd.to_datetime(r.date, errors='raise')
    cutoff = dates.sort_values().iloc[int(len(r) * .8)]
    train, test = r[dates < cutoff], r[dates >= cutoff]
    assert dates.loc[train.index].max() < dates.loc[test.index].min()
    tasks.append(('chronological', 1, train, test, sources, str(out)))
    manifest.extend({'evaluation': 'chronological', 'fold': 1, 'test_row_id': int(j)} for j in test.index)
    pd.DataFrame(manifest).to_csv(out / 'personal_split_manifest.csv', index=False)
    audit['chronological_cutoff'] = str(cutoff.date())
    dump(out / 'data_audit.json', audit)
    print('AUDIT', json.dumps({k: v for k, v in audit.items() if k in ['personal', 'mitul', 'moneydata']}), flush=True)

    # Evaluate the supplied frozen model before fitting any new model.
    frozen = joblib.load(args.model)
    assert set(frozen['model'].classes_) == set(r.y.unique())
    ext_predictions = {'frozen_v3': predict_frame(frozen, money, memory=False)}
    print('FROZEN MONEYDATA', score(money.y, ext_predictions['frozen_v3'].ml), flush=True)
    folds = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_fold, tasks):
            folds.extend(result)
    dump(out / 'fold_metrics.json', folds)
    scores, perclass, confusion = [], [], []
    for evaluation in ['description_grouped', 'merchant_grouped', 'chronological']:
        for variant in VARIANTS:
            pieces = [pd.read_pickle(out / f['prediction_checkpoint']) for f in folds
                      if f['evaluation'] == evaluation and f['variant'] == variant]
            all_pred = pd.concat(pieces).sort_values('row_id')
            if evaluation != 'chronological':
                assert len(all_pred) == len(r) and all_pred.row_id.nunique() == len(r)
            for component in ['ml', 'hybrid']:
                write_metrics(all_pred, evaluation, variant, component, perclass, confusion, scores)
            # Majority fitted separately on each training split, not on test labels.
            if variant == 'personal_only':
                base = []
                for n, i, tr, te, _, _ in tasks:
                    if n == evaluation:
                        base.append(pd.DataFrame({'y': te.y, 'ml': tr.y.value_counts().index[0]}))
                base = pd.concat(base)
                write_metrics(base, evaluation, 'training_majority', 'ml', perclass, confusion, scores)
    # Full-data candidates are evaluated on MoneyData only; its labels do not fit anything.
    # Clear source descriptions overlapping the external test without inspecting test labels.
    external_sources = {name: d[~d.g.isin(money.g)] for name, d in sources.items()}
    external_fit_logs = []
    for variant in VARIANTS:
        bundle, caught = fit_variant(r, external_sources, variant)
        pred = predict_frame(bundle, money, memory=False)
        ext_predictions[variant] = pred
        external_fit_logs.append({'variant': variant, 'warnings': caught,
                                  'source_rows': {k: len(v) for k, v in external_sources.items()}})
        print('MONEYDATA', variant, score(pred.y, pred.ml), flush=True)
    majority = r.y.value_counts().index[0]
    ext_predictions['personal_training_majority'] = pd.DataFrame({'row_id': money.index, 'y': money.y, 'ml': majority})
    money_masks = {
        'moneydata_all_mapped': np.ones(len(money), dtype=bool),
        'moneydata_novel_description_vs_v3': money.novel_description_vs_v3.to_numpy(),
        'moneydata_novel_family_vs_v3': money.novel_family_vs_v3.to_numpy(),
    }
    for evaluation, mask in money_masks.items():
        for variant, pred in ext_predictions.items():
            d = pred.iloc[np.flatnonzero(mask)]
            if len(d):
                write_metrics(d, evaluation, variant, 'ml', perclass, confusion, scores)
    dump(out / 'external_fit_logs.json', external_fit_logs)
    pd.DataFrame(scores).to_csv(out / 'comparison_scores.csv', index=False)
    pd.DataFrame(perclass).to_csv(out / 'per_category_scores.csv', index=False)
    pd.DataFrame(confusion).to_csv(out / 'confusion_counts.csv', index=False)
    # Coverage/accuracy is descriptive; no calibration or threshold selection on this test.
    threshold_rows = []
    for variant, pred in ext_predictions.items():
        if 'score' not in pred:
            continue
        for threshold in [.5, .6, .7, .8, .9]:
            accept = pred.score.ge(threshold)
            threshold_rows.append({'variant': variant, 'threshold': threshold, 'accepted_rows': int(accept.sum()),
                                   'coverage': float(accept.mean()),
                                   'accuracy_accepted': float(pred.loc[accept, 'ml'].eq(pred.loc[accept, 'y']).mean()) if accept.any() else None})
    pd.DataFrame(threshold_rows).to_csv(out / 'external_review_thresholds.csv', index=False)
    print('COMPLETE', pd.DataFrame(scores).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--personal', required=True, type=Path)
    parser.add_argument('--current', required=True, type=Path)
    parser.add_argument('--mitul', required=True, type=Path)
    parser.add_argument('--money', required=True, type=Path)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    run(parser.parse_args())
