"""Reproduce RQ2 from the shared frozen NYC 311 CSV. Run: python rq2.py"""
from __future__ import annotations

import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats


BOROUGHS = ['Brooklyn', 'Manhattan', 'Queens', 'Staten Island']


def run(command, log, project, work):
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               encoding='utf-8', errors='replace')
    for line in process.stdout:
        clean = line.replace(str(project), '.').replace(str(work), '<temporary>')
        print(clean, end='', flush=True)
        log.write(clean)
        log.flush()
    if process.wait():
        raise RuntimeError('An analysis step failed; see tables/rq2/run_log.txt.')


def export_summaries(work):
    tab = work / 'tables'
    seq = work / 'sequential_results'
    effects = pd.read_csv(seq / 'sequential_borough_effects.csv')
    fits = pd.read_csv(seq / 'sequential_model_summaries.csv')
    summaries = pd.read_csv(tab / 'model_summaries.csv')
    final = effects[effects.stage.eq(3)].copy()
    ratio = final.series.eq('gamma_positive')
    final['effect_measure'] = np.where(ratio, 'Gamma mean-time ratio', 'OLS difference in days')
    final['effect'] = np.where(ratio, np.exp(final.estimate), final.estimate)
    for dest, source in [('cluster_ci_low', 'day_cluster_ci_low'),
                         ('cluster_ci_high', 'day_cluster_ci_high'),
                         ('hc1_ci_low', 'ci_low'), ('hc1_ci_high', 'ci_high')]:
        final[dest] = np.where(ratio, np.exp(final[source]), final[source])
    final.to_csv(tab / 'final_borough_contrasts.csv', index=False, float_format='%.17g')
    final[final.series.isin(['ols_positive', 'gamma_positive'])].to_csv(
        tab / 'common_sample_comparison.csv', index=False, float_format='%.17g')
    fits.to_csv(tab / 'model_fit_sequence.csv', index=False, float_format='%.17g')
    final.to_csv(tab / 'inference_comparison.csv', index=False, float_format='%.17g')
    effects_all = pd.read_csv(tab / 'borough_effects_all_models.csv')
    effects_all[~effects_all.model.isin(['ols_unadjusted', 'ols_positive_unadjusted',
                                       'gamma_unadjusted', 'ols_positive_adjusted'])].to_csv(
        tab / 'sensitivity_summary.csv', index=False, float_format='%.17g')
    summaries[summaries.model.isin(['ols_adjusted', 'ols_positive_adjusted',
                                   'gamma_adjusted'])].to_csv(
        tab / 'diagnostic_summary.csv', index=False, float_format='%.17g')

    # These are checks against the existing report, not substituted model outputs.
    checks = []
    expected_n = {'ols_all': 3158444, 'ols_positive': 3099672,
                  'gamma_positive': 3099672}
    for row in fits.itertuples():
        checks.append({'check': f'{row.series}_M{row.stage}_sample_size',
                       'passed': row.n == expected_n[row.series]})
        checks.append({'check': f'{row.series}_M{row.stage}_creation_day_clusters',
                       'passed': row.cluster_days == 305})
    for stage, target in enumerate([.001231, .324624, .325493, .337182]):
        actual = fits.loc[fits.series.eq('ols_all') & fits.stage.eq(stage),
                          'r_squared'].iloc[0]
        checks.append({'check': f'OLS_M{stage}_reported_R_squared',
                       'actual': float(actual), 'reported': target,
                       'passed': abs(actual - target) < .0000005})
    for series, expected in [('ols_all', [.644, .302, .478, -.802]),
                             ('gamma_positive', [1.032, .894, 1.023, .891])]:
        rows = final[final.series.eq(series)].set_index('borough')
        for borough, target in zip(BOROUGHS, expected):
            actual = float(rows.loc[borough, 'effect'])
            checks.append({'check': f'{series}_{borough}_reported_effect',
                           'actual': actual, 'reported': target,
                           'passed': abs(actual - target) < .0005})
    checks = [{k: bool(v) if isinstance(v, (bool, np.bool_)) else v
               for k, v in row.items()} for row in checks]
    if not all(row['passed'] for row in checks):
        raise AssertionError('Computed results differ from the report; inspect verification checks.')
    staged = json.loads((seq / 'sequential_verification.json').read_text())
    if not staged['all_passed']:
        raise AssertionError('Staged-model numerical verification failed.')
    result = {'all_passed': True, 'full_request_estimation': True,
              'report_checks': checks, 'staged_model_verification': staged,
              'model_counts': {'primary_and_sensitivity_fits': len(summaries),
                               'staged_fits': len(fits),
                               'unique_specifications': 23},
              'inference_note': 'Primary and staged results use creation-day clustering. '
                                'Sensitivity joint tests use request-level HC1.',
              'diagnostic_note': 'Models use all eligible requests; only displayed residual '
                                 'plots use 50,000 fixed source-row positions.'}
    (tab / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')


def make_figures(work):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 230})
    tab, figdir = work / 'tables', work / 'figures'
    figdir.mkdir(exist_ok=True)
    blue, orange, gray = '#245b82', '#b86227', '#747b81'
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), layout='constrained')
    for ax, model, ratio in zip(axes, ['ols_positive_adjusted', 'gamma_adjusted'],
                               [False, True]):
        co = pd.read_csv(tab / f'{model}_coefficients.csv').set_index('term')
        co = co.loc[['borough=' + b for b in BOROUGHS]]
        values = [co[x].to_numpy() for x in ['estimate', 'ci_low', 'ci_high',
                                           'day_cluster_ci_low', 'day_cluster_ci_high']]
        beta, lo, hi, cl, ch = [np.exp(x) for x in values] if ratio else values
        y = np.arange(4)
        ax.errorbar(beta, y, xerr=[beta - cl, ch - beta], fmt='none',
                    ecolor=orange, elinewidth=3, capsize=4,
                    label='Creation-day cluster 95% CI')
        ax.errorbar(beta, y, xerr=[beta - lo, hi - beta], fmt='o',
                    color=blue, capsize=2, label='HC1 95% CI', zorder=3)
        ax.axvline(1 if ratio else 0, color=gray, ls='--', lw=1)
        ax.set_yticks(y, BOROUGHS)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.15)
        ax.set_xlabel('Gamma mean-time ratio versus Bronx' if ratio
                      else 'OLS difference in days versus Bronx')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2,
               fontsize=9, frameon=False)
    fig.savefig(figdir / 'rq2_same_sample.png')
    plt.close(fig)

    summary = pd.read_csv(tab / 'model_summaries.csv').set_index('model')
    data = pd.read_csv(work / 'data' / 'diagnostic_plot_records.csv')
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7), layout='constrained')
    o = data[data.eligible_ols.eq(1)]
    res = o.closure_time_days - o.ols_adjusted_fitted
    axes[0, 0].scatter(o.ols_adjusted_fitted, res, s=1, alpha=.13,
                       color=blue, rasterized=True)
    axes[0, 0].axhline(0, color=gray, lw=1)
    axes[0, 0].set(xlabel='OLS fitted days', ylabel='Residual days',
                   title='OLS residual pattern')
    q = stats.probplot(res.to_numpy(), dist='norm', fit=False)
    axes[0, 1].plot(*q, '.', ms=1, color=blue)
    axes[0, 1].set(xlabel='Normal quantile', ylabel='Residual quantile',
                   title='OLS normal Q-Q')
    g = data[data.eligible_gamma.eq(1)]
    mu = g.gamma_adjusted_fitted
    ss = summary.loc['gamma_adjusted']
    pearson = (g.closure_time_days - mu) / (mu * np.sqrt(ss.pearson_dispersion))
    axes[1, 0].scatter(mu, pearson, s=1, alpha=.13, color=blue, rasterized=True)
    axes[1, 0].set_xscale('log')
    axes[1, 0].axhline(0, color=gray, lw=1)
    axes[1, 0].set(xlabel='Gamma fitted days (log)', ylabel='Scaled Pearson residual',
                   title='Gamma residual pattern')
    pit = stats.gamma.cdf(g.closure_time_days, a=ss.gamma_shape_mle,
                         scale=mu / ss.gamma_shape_mle)
    qs = stats.norm.ppf(np.clip(pit, 1e-10, 1 - 1e-10))
    q = stats.probplot(qs, dist='norm', fit=False)
    axes[1, 1].plot(*q, '.', ms=1, color=blue)
    axes[1, 1].plot([-4, 4], [-4, 4], color=gray, ls='--', lw=1)
    axes[1, 1].set(xlabel='Normal quantile', ylabel='Gamma CDF normal score',
                   title='Gamma distribution Q-Q')
    fig.savefig(figdir / 'rq2_residual_diagnostics.png')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    project = args.project_root.resolve()
    support = Path(__file__).resolve().parent / '_rq2'
    shared = project / 'data' / 'clean' / 'nyc311_2026_ytd_closed_clean.csv'
    reference = project / 'tables' / 'rq1' / 'borough_descriptive_statistics.csv'
    for required in [shared, reference, support / 'prepare_data.py',
                     support / 'run_analysis.py', support / 'fit_sequential.py']:
        if not required.is_file():
            parser.error('Missing required project file: ' + str(required.relative_to(project)))
    target = project / 'tables' / 'rq2'
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='stat5291_rq2_') as tmp:
        work = Path(tmp)
        with (target / 'run_log.txt').open('w', encoding='utf-8') as log:
            run([sys.executable, str(support / 'prepare_data.py'), str(shared),
                 str(work), str(reference)], log, project, work)
            for prepared in (work / 'tables').iterdir():
                prepared.rename(prepared.with_name('step1_' + prepared.name))
            shutil.copy2(support / 'run_analysis.py', work / 'code' / 'run_analysis.py')
            run([sys.executable, str(support / 'run_analysis.py'), '--root', str(work)],
                log, project, work)
            run([sys.executable, str(support / 'fit_sequential.py'), str(work),
                 str(work / 'sequential_results')], log, project, work)
            export_summaries(work)
            make_figures(work)
        # Publish only verified RQ2 outputs. Shared data and other RQs are untouched.
        for p in (work / 'tables').iterdir():
            shutil.copy2(p, target / p.name)
        shutil.copytree(work / 'sequential_results', target / 'sequential', dirs_exist_ok=True)
        figure_target = project / 'figures' / 'rq2'
        figure_target.mkdir(parents=True, exist_ok=True)
        for p in (work / 'figures').glob('*.png'):
            shutil.copy2(p, figure_target / p.name)
    import matplotlib
    versions = {'Python': platform.python_version(), 'numpy': np.__version__,
                'pandas': pd.__version__, 'scipy': scipy.__version__,
                'matplotlib': matplotlib.__version__}
    (target / 'sessionInfo.txt').write_text(
        '\n'.join(f'{k}: {v}' for k, v in versions.items()) + '\n', encoding='utf-8')
    print('RQ2 complete: verified tables in tables/rq2 and plots in figures/rq2.')


if __name__ == '__main__':
    main()
