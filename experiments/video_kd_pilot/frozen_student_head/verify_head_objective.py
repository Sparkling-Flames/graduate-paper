"""One synthetic cross-implementation check; never reads project clips."""
from pathlib import Path
import json
import warnings

import numpy as np
from scipy.optimize import check_grad
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from fit_heads import fit_readout, objective, POSITIVE_LOWER_BOUND, sha


def main():
    rng = np.random.default_rng(713)
    raw = rng.normal(size=(80, 32))
    raw[:, -1] = 2.
    flipped = raw + .15 * rng.normal(size=raw.shape)
    flipped[:, -1] = 2.
    labels = (raw[:, 0] - .7 * raw[:, 1] + .6 * rng.normal(size=len(raw)) > 0).astype(int)
    penalty = .01
    ours = fit_readout(raw, flipped, labels, penalty)
    x = np.concatenate([raw, flipped])
    y = np.tile(labels, 2)
    weights = np.full(len(y), .5)
    z = (x - ours["center"]) / ours["scale"]
    # sklearn's sum-normalized L2 uses 1/(C*sum(sample_weight)).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        reference = LogisticRegression(C=1/(penalty*weights.sum()), solver="lbfgs", tol=1e-10,
                                       max_iter=5000).fit(z, y, sample_weight=weights)
    ours_theta = np.r_[ours["standardized_coefficient"], ours["standardized_intercept"]]
    ref_theta = np.r_[reference.coef_[0], reference.intercept_[0]]
    coefficient_error = float(np.max(np.abs(ours_theta-ref_theta)))
    objective_error = float(abs(objective(ours_theta,z,y,weights,penalty)[0]-objective(ref_theta,z,y,weights,penalty)[0]))
    assert coefficient_error < 2e-5 and objective_error < 1e-10
    theta = rng.normal(size=z.shape[1]+1)
    gradient_error = float(check_grad(lambda t:objective(t,z,y,weights,penalty)[0],
                                     lambda t:objective(t,z,y,weights,penalty)[1],theta))
    assert gradient_error < 2e-6
    folded = x @ ours["raw_coefficient"] + ours["raw_intercept"]
    standardized = z @ ours["standardized_coefficient"] + ours["standardized_intercept"]
    folding_error = float(np.max(np.abs(folded-standardized)))
    assert folding_error < 1e-12 and ours["scale"][-1] == 1

    m = np.linspace(-2,2,80)[:,None]
    reverse_labels = (m[:,0]<0).astype(int)
    positive = fit_readout(m,m,reverse_labels,.01,positive=True)
    assert positive["metadata"]["positive_bound_active"]
    assert positive["raw_coefficient"][0] > 0
    scores = m[:,0]*positive["raw_coefficient"][0] + positive["raw_intercept"]
    assert roc_auc_score(reverse_labels,m[:,0]) == roc_auc_score(reverse_labels,scores)
    result = dict(synthetic_only=True, project_clips_read=False,
                  sklearn_coefficient_max_absolute_difference=coefficient_error,
                  sklearn_objective_absolute_difference=objective_error,
                  analytic_gradient_finite_difference_l2_error=gradient_error,
                  scaler_folding_max_absolute_difference=folding_error,
                  zero_variance_dimension_handled=True,
                  positive_constraint_bound_test=True,
                  positive_constraint_projected_gradient=positive["metadata"]["projected_gradient_max_absolute"],
                  positive_standardized_lower_bound=POSITIVE_LOWER_BOUND,
                  implementation_sha256=sha(Path(__file__).with_name("fit_heads.py")))
    Path(__file__).with_name("implementation_check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
