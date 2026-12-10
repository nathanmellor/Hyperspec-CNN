import numpy as np
from scipy.stats import t,ttest_ind


def t_test_nadeau_bengio_corrected_v0(set1,set2):
    
    n=len(set1)
    assert len(set1)==len(set2)
    
    diffs = set1-set2
    mean_diffs = np.mean(set1)-np.mean(set2)#np.mean(diffs)
    #print('means',mean_diffs,np.mean(set1)-np.mean(set2))
    #variance = np.sum((diffs-mean_diffs)**2)/(n-1)
    
    sx1 = (1/(n-1))*np.sum((set1-np.mean(set1))**2)
    sx2 = (1/(n-1))*np.sum((set2-np.mean(set2))**2)

    #pool_std = np.sqrt((sx1+sx2)/2.0)
    #print('stds',sx1,sx2,pool_std,np.sqrt(variance))
    
    correction = (1/n)/(1-1/n)

    se_corrected = pool_std*np.sqrt((1/n+correction))
    
    t_stat = mean_diffs/se_corrected

    df=n-1
    
    p = t.sf(abs(t_stat),df)*2.0
    
    return t_stat,p,df
    


def t_test_nadeau_bengio_corrected(set1,set2):
    
    
    n=len(set1)
    assert len(set1)==len(set2)
    
    diffs = set1-set2
    
    correction = (1/n)/(1-1/n)

    se_corrected = np.sqrt((1/n+correction)*np.var(diffs,ddof=1))
    
    t_stat = np.mean(diffs)/se_corrected

    df=n-1
    
    p = t.sf(abs(t_stat),df)*2.0
    
    return t_stat,p,df
    
def t_test_paired(set1,set2):
    
    
    n=len(set1)
    assert len(set1)==len(set2)
    
    diffs = set1-set2
    
    correction = 0#(1/n)/(1-1/n)

    se_corrected = np.sqrt((1/n+correction)*np.var(diffs,ddof=1))
    
    t_stat = np.mean(diffs)/se_corrected

    df=n-1
    
    p = t.sf(abs(t_stat),df)*2.0
    
    return t_stat,p,df
    
def t_test_welch(set1,set2):
    
    
    n=len(set1)
    assert len(set1)==len(set2)
    
    diffs = set1-set2
    
    mean_diff=np.mean(set1)-np.mean(set2)
    
    sd1 = np.std(set1)
    sd2 = np.std(set2)
    
    print(np.mean(set1),np.mean(set2),sd1,sd2)
    
    correction = 0#(1/n)/(1-1/n)

    #se_corrected = np.sqrt((1/n+correction)*np.var(diffs,ddof=1))
    
    #t_stat = np.mean(diffs)/se_corrected

    t_stat = mean_diff/np.sqrt(sd1**2/len(set1)+sd2**2/len(set2))

    df=n-1
    
    p = t.sf(abs(t_stat),df)*2.0
    
    return t_stat,p,df
"""
set1 = np.array([0.1,0.2,0.05,0.35,0.4])
set2 = np.array([0.8,0.9,1.0,1.1,1.2])
set3 = np.array([9.0,12.0,13.0,11.0,10.0])

print('OG',ttest_ind(set1,set2))
print('corrected',t_test_nadeau_bengio_corrected(set1,set2))
#print('OG',ttest_ind(set2,set1))
#print('corrected',t_test_nadeau_bengio_corrected(set2,set1))
print('OG',ttest_ind(set1,set3))
print('corrected',t_test_nadeau_bengio_corrected(set1,set3))
#print('OG',ttest_ind(set3,set1))
#print('corrected',t_test_nadeau_bengio_corrected(set3,set1))
print('OG',ttest_ind(set3,set2))
print('corrected',t_test_nadeau_bengio_corrected(set3,set2))
#print('OG',ttest_ind(set2,set3))
#print('corrected',t_test_nadeau_bengio_corrected(set2,set3))
"""
"""Statistics for the reviewer responses: metrics, paired tests, CIs, Holm.

Conventions
-----------
- Errors are prediction minus observation (t/ha), so positive bias means
  over-prediction.
- Differences are model A minus model B, so for rmse a negative difference
  means model A is better.
"""

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Metrics (Reviewer 3: rmse, MAE, R2, bias, sample size)
# ---------------------------------------------------------------------------

def metrics(y_true, y_pred):
    """All the metrics Reviewer 3 asked for, for one set of predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "n": len(y_true),
        "rmse": np.sqrt(np.mean(err ** 2)),
        "mae": np.mean(np.abs(err)),
        "bias": np.mean(err),
        "r2": 1 - np.sum(err ** 2) / ss_tot,
    }


# ---------------------------------------------------------------------------
# k-fold experiments: one score per fold, paired across models
# ---------------------------------------------------------------------------

def corrected_paired_ttest(scores_a, scores_b, n_train, n_test):
    """Nadeau-Bengio corrected resampled paired t-test.

    scores_a, scores_b: per-fold rmse for two models, in the SAME fold order
        (same KFold seed, so fold i is the same split for both models).
    n_train, n_test: plots per training and test fold (288 and 72 for
        5-fold over 360 plots).

    Returns the mean difference (A - B), its 95% CI, t and the two-sided p.
    """
    d = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(d)
    se = np.sqrt((1 / k + n_test / n_train) * np.var(d, ddof=1))
    t = d.mean() / se
    df = k - 1
    p = 2 * stats.t.sf(abs(t), df)
    half_width = stats.t.ppf(0.975, df) * se
    return {"diff": d.mean(), "ci_low": d.mean() - half_width,
            "ci_high": d.mean() + half_width, "t": t, "df": df, "p": p}


# ---------------------------------------------------------------------------
# Cross-season experiments: one value per plot, paired across models
# ---------------------------------------------------------------------------

def per_plot_mean(values, plot_ids):
    """Average values (e.g. squared errors, or predictions) to one per plot.

    Use this first if a plot has several predictions (several flight dates
    or subplots); otherwise the same plot is counted many times and p-values
    come out far too small. Returns (unique_plot_ids, means), sorted by id,
    so two models processed this way stay aligned plot by plot.
    """
    plot_ids = np.asarray(plot_ids)
    values = np.asarray(values, dtype=float)
    ids = np.unique(plot_ids)
    means = np.array([values[plot_ids == i].mean() for i in ids])
    return ids, means


def paired_plot_test(sq_err_a, sq_err_b):
    """Paired t-test on per-plot squared errors (one value per plot).

    Tests whether the two models' mean squared errors differ, which is the
    same question as whether their rmse differs.
    """
    res = stats.ttest_rel(sq_err_a, sq_err_b)
    return {"t": res.statistic, "df": len(sq_err_a) - 1, "p": res.pvalue}


def bootstrap_ci(y_true, pred_a, pred_b=None, plot_ids=None, metric="rmse",
                 n_boot=10000, seed=13):
    """95% bootstrap CI over plots, for one model or a difference A - B.

    y_true, pred_a, pred_b: one entry per prediction, all in the same row
        order (pred_b only when you want a CI for the difference A - B).
    plot_ids: plot id for each row. If a plot has several rows (several
        flight dates or subplots), whole plots are resampled with all their
        rows, so the metric matches the one reported in the figures.
        Leave as None if there is exactly one row per plot.
    metric: any key returned by metrics(), e.g. "rmse", "mae", "bias", "r2".
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = None if pred_b is None else np.asarray(pred_b, dtype=float)
    if plot_ids is None:
        plot_ids = np.arange(len(y_true))
    plot_ids = np.asarray(plot_ids)
    plots = np.unique(plot_ids)
    rows_of = {p: np.flatnonzero(plot_ids == p) for p in plots}
    stat = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.choice(plots, size=len(plots), replace=True)
        idx = np.concatenate([rows_of[p] for p in chosen])
        value = metrics(y_true[idx], pred_a[idx])[metric]
        if pred_b is not None:
            value -= metrics(y_true[idx], pred_b[idx])[metric]
        stat[b] = value
    return np.percentile(stat, [2.5, 97.5])


# ---------------------------------------------------------------------------
# Multiple comparisons
# ---------------------------------------------------------------------------

def holm(p_values):
    """Holm-adjusted p-values, in the same order as the input.

    Apply to one family of tests at a time (e.g. the 10 model pairs for one
    dataset). Compare the adjusted values with 0.05 as usual.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running_max
    return adjusted


if __name__ == "__main__":
    # Small self-check with made-up numbers.
    rng = np.random.default_rng(0)
    folds_cnn = np.array([0.78, 0.81, 0.75, 0.80, 0.77])
    folds_ridge = folds_cnn + rng.normal(0.08, 0.02, 5)
    print(corrected_paired_ttest(folds_cnn, folds_ridge, n_train=288, n_test=72))

    y = rng.normal(8.6, 1.2, 360)
    a = y + rng.normal(0, 1.0, 360)
    b = y + rng.normal(0.3, 1.3, 360)
    print(metrics(y, a))
    print(paired_plot_test((a - y) ** 2, (b - y) ** 2))
    print(bootstrap_ci(y, a, b, metric="rmse", n_boot=2000))
    print(holm([0.01, 0.04, 0.03, 0.2]))
