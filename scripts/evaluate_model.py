#!/usr/bin/env python
import argparse
import numpy as np
import os
import pickle as pkl 
import polars as pl
import torch
import yaml

from sys import argv
from sklearn.metrics import roc_curve
from tqdm import tqdm
from dire.model_utils import load_previous_training_state, create_model
from dire.aux_utils import ABTextDataset, expand_samples_eval, to_device

def parse_args(argv):
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--config', '-c', required=True, help='Configuration file to use for building model.')
    parser.add_argument('--folder', '-f', required=True, help='Folder where config file is located. Output files will be generated here.')

    arguments = parser.parse_args(argv)

    return arguments


def _antibiotic_y_true(ab, truths, outputs_per_antibiotic):
    if outputs_per_antibiotic[ab] == 2:
        return np.array([0 if t == 'S' else 1 for t in truths], dtype=int)
    return np.array([0 if t in ('S', 'I') else 1 for t in truths], dtype=int)


def _roc_optimal_threshold(y_true, y_score):
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return None

    fpr, tpr, thr = roc_curve(y_true, y_score)
    dist = np.sqrt((1 - tpr)**2 + fpr**2)

    finite = np.isfinite(dist) & np.isfinite(thr)
    if not finite.any():
        return None

    return float(thr[finite][np.argmin(dist[finite])])


def compute_classification_thresholds(df, config, min_samples=20):
    outputs_per_antibiotic = config['model']['n_outputs_per_antibiotic']

    def threshold_for(ab, g):
        y_true = _antibiotic_y_true(ab, g['true'].to_list(), outputs_per_antibiotic)
        y_score = np.array(g['pR'].to_list(), dtype=float)
        return _roc_optimal_threshold(y_true, y_score)

    # Fallback: pooled across panel size, per (antibiotic, species).
    sp_fallback = {}
    for (ab, sp), g in df.group_by(['antibiotic', 'species']):
        best = threshold_for(ab, g)
        if best is not None:
            sp_fallback[(ab, sp)] = best

    # Finest grain: per (antibiotic, species, n_ast_results), only trusted
    # once there are enough data points to make the ROC estimate meaningful.
    thresholds = {}
    for (ab, sp, n_ast), g in df.group_by(['antibiotic', 'species', 'n_ast_results']):
        best = threshold_for(ab, g) if g.height >= min_samples else None

        if best is None:
            best = sp_fallback.get((ab, sp))
        if best is None:
            best = 0.5

        thresholds[(ab, sp, n_ast)] = best

    return thresholds


def predict_batches(dataloader, amr_prediction_model, config, antibiotics, device, pad_id, thresholds=None,
                    extra_fields=None):
    """Run inference over `dataloader`, returning one dict per (sample, tested antibiotic).

    Shared by predict_ast_results (random/class-based eval sampling) and
    evaluate_standard_panels.py's panel-specific sampling, which build different
    x/y data but need identical per-batch prediction/thresholding logic.
    `extra_fields`, if given, is merged into every row (e.g. a fixed 'predictors' column).
    """
    amr_prediction_model.eval()
    n_outputs_per_antibiotic = config['model']['n_outputs_per_antibiotic']

    rows = []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            token_ids, year, month, age, species_batch, sample_type_batch, sex_batch, lab_batch, x_pos, y_resp, y_pos = to_device(batch, device)

            attention_mask = (token_ids != pad_id).long()
            logits_list = amr_prediction_model(token_ids, year, month, age, attention_mask)

            for ab_idx, logits_ab in enumerate(logits_list):
                mask = y_pos[:, ab_idx] == 1
                if mask.sum() == 0:
                    continue

                logits = logits_ab[mask]
                targets = y_resp[mask, ab_idx]
                softmax = torch.softmax(logits, dim=1)

                sample_indices = mask.nonzero(as_tuple=False).squeeze(1)
                batch_species_flat = [species_batch[i] for i in sample_indices]
                batch_sample_type_flat = [sample_type_batch[i] for i in sample_indices]
                batch_sex_flat = [sex_batch[i] for i in sample_indices]
                batch_age_flat = [age[i].cpu().item() for i in sample_indices]
                batch_lab_flat = [lab_batch[i] for i in sample_indices]
                batch_n_ast_flat = [int(x_pos[i].sum().cpu()) for i in sample_indices]

                n_outputs = n_outputs_per_antibiotic[antibiotics[ab_idx]]

                if n_outputs == 2:
                    pS = softmax[:, 0]
                    pR = softmax[:, 1]
                    pI = torch.zeros_like(pS)

                    if thresholds is None:
                        preds = torch.argmax(softmax, dim=1).cpu().numpy()
                    else:
                        softmax_np = softmax[:, 1].cpu().numpy()
                        threshold_vals = np.array([
                            thresholds.get((antibiotics[ab_idx], sp, n_ast), 0.5)
                            for sp, n_ast in zip(batch_species_flat, batch_n_ast_flat)
                        ])
                        preds = np.where(softmax_np >= threshold_vals, 1, 0)
                else:
                    pS = softmax[:, 0]
                    pI = softmax[:, 1]
                    pR = softmax[:, 2]

                    if thresholds is None:
                        preds = torch.argmax(softmax, dim=1).cpu().numpy()
                    else:
                        pR_np = pR.cpu().numpy()
                        pI_np = pI.cpu().numpy()
                        pS_np = pS.cpu().numpy()
                        threshold_vals = np.array([
                            thresholds.get((antibiotics[ab_idx], sp, n_ast), 0.5)
                            for sp, n_ast in zip(batch_species_flat, batch_n_ast_flat)
                        ])
                        preds = np.where(pR_np >= threshold_vals, 2, 0)
                        # Once R is ruled out by the threshold, decide S vs I by directly
                        # comparing the two survivors -- not by falling back to the raw,
                        # R-inclusive argmax, which can disagree with pI vs pS whenever pR
                        # was the largest raw probability but still lost the threshold check.
                        preds = np.where((preds == 0) & (pI_np > pS_np), 1, preds)

                for i in range(len(batch_species_flat)):
                    row = {
                        'lab': batch_lab_flat[i],
                        'age': batch_age_flat[i],
                        'sex': batch_sex_flat[i],
                        'species': batch_species_flat[i],
                        'antibiotic': antibiotics[ab_idx],
                        'sample_type': batch_sample_type_flat[i],
                        'n_ast_results': batch_n_ast_flat[i],
                        'true': int(targets[i].item()),
                        'pred': int(preds[i]),
                        'pS': float(pS[i].item()),
                        'pI': float(pI[i].item()),
                        'pR': float(pR[i].item()),
                    }
                    if extra_fields:
                        row.update(extra_fields)
                    rows.append(row)

    return rows


def label_phenotypes(results_df, config):
    """Map numeric true/pred class codes to phenotype letters (S/I/R), per antibiotic
    (the number of classes - 2 vs 3 - depends on the antibiotic)."""
    n_outputs_per_antibiotic = config['model']['n_outputs_per_antibiotic']
    for abx, n_cls in n_outputs_per_antibiotic.items():
        mapping = {0: 'S', 1: 'R'} if n_cls == 2 else {0: 'S', 1: 'I', 2: 'R'}
        results_df = results_df.with_columns(
            pl.when(pl.col('antibiotic') == abx)
            .then(pl.col('true').map_elements(lambda v: mapping.get(int(v), v), return_dtype=pl.String))
            .otherwise(pl.col('true')).alias('true'),
            pl.when(pl.col('antibiotic') == abx)
            .then(pl.col('pred').map_elements(lambda v: mapping.get(int(v), v), return_dtype=pl.String))
            .otherwise(pl.col('pred')).alias('pred')
        )
    return results_df


def predict_ast_results(df, config, amr_prediction_model, device, vocab, pad_id, thresholds=None):
    model_cfg = config['model']
    data_cfg = config['test']

    max_n_tokens = model_cfg['max_n_tokens']
    batch_size = data_cfg['batch_size']
    n_metadata = config['train']['n_metadata']
    encode_response = model_cfg['encode_response']

    antibiotics = list(dict.fromkeys(k.split('_')[0] for k in encode_response))

    num_workers = min(4, os.cpu_count() or 1)
    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0

    x, y = expand_samples_eval(df, config, n_metadata, 0, 6)

    dataset = ABTextDataset(x, y, vocab, antibiotics, max_n_tokens, encode_response)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size, shuffle=False, num_workers=num_workers,
                                             pin_memory=pin_memory, persistent_workers=persistent_workers)

    rows = predict_batches(dataloader, amr_prediction_model, config, antibiotics, device, pad_id, thresholds)

    if not rows:
        return pl.DataFrame({
            'lab': [], 'age': [], 'sex': [], 'species': [], 'antibiotic': [],
            'sample_type': [], 'n_ast_results': [], 'true': [], 'pred': [],
            'pS': [], 'pI': [], 'pR': []
        })

    return label_phenotypes(pl.DataFrame(rows), config)


def _conformal_labels(ab, n_outputs_per_antibiotic):
    return ['S', 'R'] if n_outputs_per_antibiotic[ab] == 2 else ['S', 'I', 'R']


def compute_q_hats(cal_results, config, alpha=0.05, min_samples=100):
    """Per (antibiotic, species, n_ast_results, phenotype) split-conformal nonconformity
    quantiles, estimated from a calibration set at confidence level 1 - alpha.

    Nonconformity scores shift substantially with n_ast_results (more revealed context
    -> sharper, lower-nonconformity predictions), so pooling across it (as the original
    evaluate_model.py does) risks under-covering low-context predictions and producing
    needlessly large prediction sets for high-context ones. The fine-grained group is
    only trusted once it has at least min_samples calibration points *for that specific
    label* (not just the (ab, sp, n_ast) group overall, since that's the sample size the
    quantile itself is estimated from); otherwise this falls back to the (antibiotic,
    species, phenotype) q_hat pooled across n_ast_results -- i.e. exactly what
    evaluate_model.py already computes -- mirroring compute_classification_thresholds's
    sp_fallback pattern.
    """
    cal_results = cal_results.with_columns(
        (1.0 - pl.col('pS')).alias('nonconf_S'),
        (1.0 - pl.col('pI')).alias('nonconf_I'),
        (1.0 - pl.col('pR')).alias('nonconf_R'),
    )
    n_outputs_per_antibiotic = config['model']['n_outputs_per_antibiotic']

    def quantile_for(label_group, lbl):
        vals = label_group.get_column(f'nonconf_{lbl}').sort().to_list()
        n = len(vals)
        if n == 0:
            return None

        k = int(np.ceil((n + 1) * (1 - alpha)))
        k = min(max(k, 1), n)
        return float(vals[k - 1])

    # Fallback: pooled across panel size (n_ast_results), per (antibiotic, species, label).
    sp_fallback = {}
    for (abx, sp), g in cal_results.group_by(['antibiotic', 'species']):
        for lbl in _conformal_labels(abx, n_outputs_per_antibiotic):
            q = quantile_for(g.filter(pl.col('true') == lbl), lbl)
            if q is not None:
                sp_fallback[(abx, sp, lbl)] = q

    # Finest grain: per (antibiotic, species, n_ast_results, label), only trusted
    # once there are enough calibration points (for that label) to make the quantile
    # estimate meaningful.
    q_hats = {}
    for (abx, sp, n_ast), g in cal_results.group_by(['antibiotic', 'species', 'n_ast_results']):
        for lbl in _conformal_labels(abx, n_outputs_per_antibiotic):
            label_group = g.filter(pl.col('true') == lbl)
            q = quantile_for(label_group, lbl) if label_group.height >= min_samples else None

            if q is None:
                q = sp_fallback.get((abx, sp, lbl))

            q_hats[(abx, sp, n_ast, lbl)] = q

    return q_hats


def apply_q_hats(results_df, q_hats, config):
    """Attach a conformal prediction set (and the q_hats used) to each row, given
    q_hats already computed (by compute_q_hats, possibly from a different dataset/run)."""
    n_outputs_per_antibiotic = config['model']['n_outputs_per_antibiotic']

    conformal_sets = []
    q_used = []

    for row in results_df.iter_rows(named=True):
        abx = row['antibiotic']
        sp = row['species']
        n_ast = row['n_ast_results']
        p = {'S': row['pS'], 'I': row['pI'], 'R': row['pR']}
        labels = _conformal_labels(abx, n_outputs_per_antibiotic)

        nonconf = {k: 1.0 - v for k, v in p.items()}
        valid_labels = [lbl for lbl in labels if q_hats.get((abx, sp, n_ast, lbl)) is not None]
        pred_set = [lbl for lbl in valid_labels if nonconf[lbl] <= q_hats[(abx, sp, n_ast, lbl)]]
        conformal_sets.append('/'.join(pred_set) if pred_set else '')
        q_used.append(tuple(q_hats.get((abx, sp, n_ast, lbl)) for lbl in labels))

    q_hat_str = [",".join("" if v is None else str(v) for v in tup) for tup in q_used]
    return results_df.with_columns(
        pl.Series('conformal_set', conformal_sets),
        pl.Series('q_hat', q_hat_str),
    )


def conformal_prediction(cal_results, eval_results, config):
    q_hats = compute_q_hats(cal_results.clone(), config)
    results_out = apply_q_hats(eval_results.clone(), q_hats, config)
    return results_out, q_hats


def main():
    arguments = parse_args(argv[1:])
    with open(os.path.join(arguments.folder, arguments.config), 'r') as f:
        config = yaml.safe_load(f)

    vocab = torch.load(config['vocab']['vocab'], weights_only=False)
    vocab_size = len(vocab.idx_to_token)
    config['vocab']['vocab_size'] = vocab_size
    pad_id = vocab.token_to_idx['<pad>']

    df = pl.read_csv(config['data']['dataset'], separator='\t')
    df = df.with_columns(pl.col('sentence').str.split(' '))
    df_cal = df.filter(pl.col('fold').is_in(['calibration']))
    df_eval = df.filter(pl.col('fold').is_in(['test']))

    rank = 0
    print('Initializing model...')
    amr_prediction_model = create_model(config, pad_id, rank)

    n_epochs = config['train']['n_epochs']
    _ = load_previous_training_state(arguments.folder, amr_prediction_model, n_epochs, rank)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    amr_prediction_model.to(device)

    thresholds_path = os.path.join(arguments.folder, config['model']['thresholds'])
    print('Computing classification thresholds...')
    cal_results_df = predict_ast_results(df_cal, config, amr_prediction_model, device, vocab, pad_id, thresholds=None)
    thresholds = compute_classification_thresholds(cal_results_df, config)

    with open(thresholds_path, 'wb') as f:
            pkl.dump(thresholds, f)
    
    print('Predicting AST results...')
    cal_results_df = predict_ast_results(df_cal, config, amr_prediction_model, device, vocab, pad_id, thresholds)
    eval_results_df = predict_ast_results(df_eval, config, amr_prediction_model, device, vocab, pad_id, thresholds)

    print('Performing conformal prediction...')
    df_eval_cp, q_hats = conformal_prediction(cal_results_df, eval_results_df, config)
    df_eval_cp.write_csv(os.path.join(arguments.folder, 'eval_results.tsv'), separator='\t', include_header=True)

    # Save q_hats (conformal thresholds) so other scripts can load them
    qh_path = os.path.join(arguments.folder, config['model'].get('q_hats', 'q_hats.pkl'))
    try:
        with open(qh_path, 'wb') as f:
            pkl.dump(q_hats, f)
        print(f'Saved q_hats to {qh_path}')
    except Exception as e:
        print(f'Warning: Failed to save q_hats to {qh_path}: {e}')

    print('Evaluation complete!')

if __name__ == '__main__':
    main()