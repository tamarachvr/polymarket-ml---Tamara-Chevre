"""Shared functions for the Polymarket project (used by 04_build_table.ipynb and later steps).

Sections: loading and cleaning; features at the cut-off day; check that no feature uses information
after the cut-off day; split; models (definitions, grids, tuning) shared by 05 and 06; bootstrap;
Gaussian mixture; tables at other horizons and extra features (06).
"""

# Written with the help of Claude Code (Anthropic) and Claude, at the author's request: write
# the functions shared by the notebooks (loading, cleaning, features, models, bootstrap). The
# author chose the method, reviewed the code and ran it.


import re
from pathlib import Path

import numpy as np
import pandas as pd

DAYS_BEFORE = 7  # features are measured this many days before the scheduled end date


def find_data_dir():
    """Return the project's data folder, whatever folder the code is started from."""
    here = Path.cwd()
    for p in [here, here.parent]:
        if (p / "data").exists():
            return p / "data"
    raise FileNotFoundError("data folder not found")


def load_markets(data_dir):
    """Markets of the v2 list (step 7 of 02_explore.ipynb)."""
    m = pd.read_csv(data_dir / "markets_filtered_v2.csv", dtype={"id": str, "event_id": str})
    m["created_at"] = pd.to_datetime(m["created_at"], utc=True, format="ISO8601")
    m["end_date"] = pd.to_datetime(m["end_date"], utc=True, format="ISO8601")
    return m


def load_prices(data_dir):
    """Daily prices of the v2 markets (one row per market and trading day)."""
    p = pd.read_parquet(data_dir / "daily_prices_v2.parquet")
    p["market_id"] = p["market_id"].astype(str)
    p["day"] = pd.to_datetime(p["day"])
    return p


def clean_markets(m, p):
    """Remove markets that cannot be used, before any horizon is applied.

    Returns the remaining markets and a list of (step, markets remaining) for the funnel.
    """
    funnel = [("Markets of the v2 list", len(m))]

    # 1. No daily price at all (the trades file starts on 21 November 2022)
    m = m[m["id"].isin(set(p["market_id"]))]
    funnel.append(("At least one daily price", len(m)))

    # 2. "Completed match?" markets ask whether a match is played to the end;
    #    their price is not a probability of the outcome (see 04_build_table.ipynb, section 6)
    m = m[~m["question"].str.contains("completed match", case=False, na=False)]
    funnel.append(("Not a 'Completed match?' market", len(m)))

    # 3. Same question twice in the same event: we cannot tell which copy is right, so all copies are removed
    m = m[~m.duplicated(["event_id", "question"], keep=False)]
    funnel.append(("Question not duplicated within its event", len(m)))

    # 4. First trade more than one day before the market was created (impossible dates)
    first_day = m["id"].map(p.groupby("market_id")["day"].min())
    created_day = m["created_at"].dt.tz_convert(None).dt.normalize()
    m = m[first_day >= created_day - pd.Timedelta(days=1)]
    funnel.append(("First trade not before creation", len(m)))

    return m.copy(), funnel


def add_cutoff(m, days_before=DAYS_BEFORE):
    """Add cutoff_day = scheduled end day minus `days_before` days (calendar day, no time zone).

    A daily row with day <= cutoff_day is treated as known at the cut-off.
    """
    m = m.copy()
    end_day = m["end_date"].dt.tz_convert(None).dt.normalize()
    m["cutoff_day"] = end_day - pd.Timedelta(days=days_before)
    return m


def build_features(m, p):
    """One row per market with features computed only from daily rows with day <= cutoff_day."""
    pp = p.merge(m[["id", "cutoff_day"]], left_on="market_id", right_on="id", how="inner")
    pp = pp[pp["day"] <= pp["cutoff_day"]].sort_values(["market_id", "day"])

    # Change of the daily closing price between two consecutive trading days
    pp["price_change"] = pp.groupby("market_id")["last_price"].diff()
    days_to_cutoff = (pp["cutoff_day"] - pp["day"]).dt.days
    in_7d = days_to_cutoff < 7    # the 7 days ending on the cut-off day
    in_30d = days_to_cutoff < 30  # the 30 days ending on the cut-off day

    g = pp.groupby("market_id")
    f = pd.DataFrame({
        "price_j7": g["last_price"].last(),
        "last_trade_day": g["day"].max(),
        "first_trade_day": g["day"].min(),
        "volume_to_date": g["usd_volume"].sum(),
        "trades_to_date": g["n_trades"].sum(),
        "active_days_to_date": g["day"].size(),
        "self_trade_volume_to_date": g["self_trade_volume"].sum(),
    })

    for name, mask in [("7d", in_7d), ("30d", in_30d)]:
        w = pp[mask].groupby("market_id")
        f[f"volume_{name}"] = w["usd_volume"].sum()
        f[f"trades_{name}"] = w["n_trades"].sum()
        f[f"active_days_{name}"] = w["day"].size()
        f[f"volatility_{name}"] = w["price_change"].std()
    f["traders_7d"] = pp[in_7d].groupby("market_id")["n_traders"].sum()

    # Price 7 days before the cut-off (last price on or before that day)
    old = pp[days_to_cutoff >= 7].groupby("market_id")["last_price"].last()
    f["momentum_7d"] = f["price_j7"] - old

    # Windows with no trade: zero activity (volatility and momentum stay missing)
    for col in ["volume_7d", "trades_7d", "active_days_7d", "traders_7d",
                "volume_30d", "trades_30d", "active_days_30d"]:
        f[col] = f[col].fillna(0)

    f["log_volume_to_date"] = np.log1p(f["volume_to_date"])
    f["log_volume_7d"] = np.log1p(f["volume_7d"])
    f["log_volume_30d"] = np.log1p(f["volume_30d"])
    f["self_trade_share"] = (f["self_trade_volume_to_date"] / f["volume_to_date"]).where(f["volume_to_date"] > 0)
    f.index.name = "id"
    return f.reset_index()


# ---------------------------------------------------------------------------
# Check: no feature uses information from after the cut-off day (no lookahead)
# ---------------------------------------------------------------------------

PRICE_COLUMNS = ["last_price", "usd_volume", "n_trades", "n_traders", "self_trade_volume"]


def check_no_lookahead(table, p, m_clean=None, n_event_checks=500, seed=42):
    """Show that the features of `table` use no daily row dated after each market's cut-off day.

    1. Every daily row dated after the cut-off day of its market is replaced by random values
       (prices, volumes, trades). The features are computed again from these corrupted prices:
       if they only use rows on or before the cut-off day, they must be exactly the same.
       Checked for build_features (features of the table) and extra_price_features (06).
    2. Event features (06) use the prices of OTHER markets of the event, at this market's cut-off day.
       For `n_event_checks` random markets, they are computed again from the prices of the event cut
       at that market's cut-off day (nothing after it exists), and must be the same.
    Raises an AssertionError if any feature changes. Returns a small table of what was checked.
    """
    cutoff = table.set_index("id")["cutoff_day"]
    clean = p.copy()
    clean[PRICE_COLUMNS] = clean[PRICE_COLUMNS].astype(float)
    future = (clean["day"] > clean["market_id"].map(cutoff)).to_numpy()  # False for markets not in the table
    noisy = clean.copy()
    rng = np.random.default_rng(seed)
    noisy.loc[future, "last_price"] = rng.uniform(0, 1, future.sum())
    for col in ["usd_volume", "n_trades", "n_traders", "self_trade_volume"]:
        noisy.loc[future, col] = rng.uniform(0, 1e6, future.sum())

    m = table[["id", "cutoff_day"]]
    rows = []
    for name, compute in [("build_features", lambda q: build_features(m, q)),
                          ("extra_price_features", lambda q: extra_price_features(m, q))]:
        a, b = compute(clean), compute(noisy)
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
        rows.append({"check": f"{name}: rows after the cut-off day replaced by random values",
                     "markets": len(a), "features": a.shape[1], "rows_changed": int(future.sum()),
                     "features_identical": True})

    if m_clean is not None:
        sample = table.sample(min(n_event_checks, len(table)), random_state=seed)
        full = event_price_features(sample, m_clean, clean)
        event_ids = m_clean.groupby("event_id")["id"].apply(set)
        cut = []
        for _, r in sample.iterrows():
            ids = event_ids.get(r["event_id"], set())
            q = clean[clean["market_id"].isin(ids) & (clean["day"] <= r["cutoff_day"])]
            cut.append(event_price_features(sample.loc[[r.name]], m_clean, q))
        cut = pd.concat(cut, ignore_index=True)
        pd.testing.assert_frame_equal(full.reset_index(drop=True), cut, check_dtype=False)
        rows.append({"check": "event_price_features: prices of the event cut at the market's cut-off day",
                     "markets": len(sample), "features": full.shape[1], "rows_changed": np.nan,
                     "features_identical": True})
    return pd.DataFrame(rows)


# Topic rules: checked in this order, the first match wins
TOPIC_RULES = [
    ("weather", r"temperature|°f|°c|\brain\b|\bsnow|hurricane|weather"),
    ("crypto", r"bitcoin|\bbtc\b|ethereum|\beth\b|solana|\bsol\b|\bxrp\b|crypto|dogecoin|\bdoge\b|memecoin|\btoken\b"),
    ("economics", r"\bfed\b|interest rate|inflation|\bcpi\b|\bgdp\b|recession|unemployment|s&p|nasdaq|"
                  r"\bdow\b|earnings|tariff|stock|\bipo\b|jobs report|treasury"),
    ("politics", r"election|president|trump|biden|harris|senate|congress|governor|parliament|"
                 r"prime minister|\bvote|poll|mayor|democrat|republican|minister|nominee|primary|"
                 r"cabinet|impeach|supreme court|white house|putin|zelensky|ukraine|israel|gaza|ceasefire"),
    ("sports", r"\bvs\.?\b|\bfc\b|\bnba\b|\bnfl\b|\bmlb\b|\bnhl\b|\bufc\b|premier league|la liga|serie a|"
               r"bundesliga|champions league|both teams to score|\bo/u\b|spread|tennis|\batp\b|\bwta\b|"
               r"\bf1\b|grand prix|world cup|super bowl|\bwin on\b|match|playoffs|olympic|esports|"
               r"\blol\b|counter-strike|dota|valorant|golf|\bpga\b|cricket|boxing|\bnascar\b"),
]


def topic_from_text(question, event_title):
    """Assign a broad topic from keywords in the question and the event title."""
    text = f"{question} {event_title}".lower()
    for topic, pattern in TOPIC_RULES:
        if re.search(pattern, text):
            return topic
    return "other"


def temporal_event_split(df, test_share=0.2):
    """Time-based split that keeps every market of an event on the same side.

    Each event gets the latest end date of its markets. Events are sorted by that date;
    the latest events, holding about `test_share` of the markets, form the test set.
    Returns the split labels ("train"/"test") and the split date.
    """
    event_end = df.groupby("event_id")["end_date"].max().sort_values(kind="stable")
    sizes = df.groupby("event_id").size().reindex(event_end.index)
    share = sizes.cumsum() / sizes.sum()
    split_date = event_end[share <= 1 - test_share].max()
    is_test = df["event_id"].map(event_end > split_date)
    return np.where(is_test, "test", "train"), split_date


# ---------------------------------------------------------------------------
# Modelling (05_models.ipynb)
# ---------------------------------------------------------------------------

NUMERIC_FEATURES = ["price_j7", "days_since_last_trade", "log_volume_7d", "log_volume_30d", "log_volume_to_date",
                    "trades_7d", "trades_30d", "active_days_7d", "active_days_30d", "traders_7d",
                    "volatility_7d", "volatility_30d", "momentum_7d", "self_trade_share",
                    "age_days_j7", "duration_days", "n_markets_event"]
TOPICS = ["crypto", "economics", "other", "politics", "sports", "weather"]
UNCERTAIN = (0.05, 0.95)  # uncertain zone of the price at J-7, fixed before looking at model results


def logit(p, eps=1e-4):
    """Log-odds of a probability, after clipping away from 0 and 1."""
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def model_matrix(df):
    """Feature matrix for the full models: numeric features, logit of the price, topic dummies.

    Counts with very long tails are log-transformed. Missing values are kept (NaN).
    """
    X = df[NUMERIC_FEATURES].astype(float).copy()
    for col in ["trades_7d", "trades_30d", "traders_7d", "days_since_last_trade", "age_days_j7", "duration_days"]:
        X[col] = np.log1p(X[col])
    X["logit_price_j7"] = logit(df["price_j7"].to_numpy())
    for topic in TOPICS:
        X[f"topic_{topic}"] = (df["topic"] == topic).astype(float)
    return X


def brier(y, p):
    """Brier score: mean of (probability - outcome)^2. Lower is better."""
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


# Models compared with the price (05_models.ipynb), reused at other horizons (06_robustness_extensions.ipynb).
# The grids are the settings tried by 5-fold cross-validation grouped by event, on the training set only.
RIDGE_GRID = {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]}
RF_GRID = {"randomforestclassifier__min_samples_leaf": [20, 100],
           "randomforestclassifier__max_features": ["sqrt", 0.5]}
GB_GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]}
MODELS = ["raw_price", "recalibrated_price", "logistic_simple", "logistic_ridge", "random_forest",
          "gradient_boosting", "committee"]
COMMITTEE = ["logistic_ridge", "random_forest", "gradient_boosting"]  # the committee is the mean of these three


def make_recalibration():
    """Recalibrated price: logistic regression on logit(price) only, practically no penalty."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1e6, max_iter=1000)


def make_logistic_simple():
    """Logistic regression on all features: median imputation with missing indicators, standardisation, no penalty."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=np.inf, max_iter=5000))


def make_ridge():
    """Same as make_logistic_simple, with an L2 penalty (C = 1 / penalty strength, tuned with RIDGE_GRID)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(max_iter=5000))


def make_random_forest(seed=42):
    """Random forest with median imputation and missing indicators (tuned with RF_GRID)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import RandomForestClassifier
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         RandomForestClassifier(n_estimators=200, max_samples=0.5, n_jobs=-1, random_state=seed))


def make_gradient_boosting(seed=42):
    """Histogram gradient boosting; handles missing values directly (tuned with GB_GRID)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, random_state=seed)


def make_tree(seed=42):
    """Decision tree of depth 3 (entropy), drawn as a figure only (05 and 07); not one of the compared models."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.tree import DecisionTreeClassifier
    return make_pipeline(SimpleImputer(strategy="median"),
                         DecisionTreeClassifier(max_depth=3, criterion="entropy", random_state=seed))


def tune(model, grid, X, y, groups, n_splits=5, verbose=True):
    """Choose the settings of `model` in `grid` by cross-validation grouped by event (Brier score).

    Only the training data are passed here. Returns the model refitted on all of them with the best
    settings, and the search object.
    """
    import time
    from sklearn.model_selection import GroupKFold, GridSearchCV
    start = time.time()
    search = GridSearchCV(model, grid, cv=GroupKFold(n_splits=n_splits), scoring="neg_brier_score", n_jobs=1)
    search.fit(X, y, groups=groups)
    if verbose:
        print(f"best: {search.best_params_} | CV Brier: {-search.best_score_:.4f} | {time.time() - start:.0f} s")
    return search.best_estimator_, search


def fit_and_predict(train, test, X_train, X_test, seed=42):
    """Fit the models of 05_models.ipynb on (train, X_train) and return their test predictions (columns MODELS)."""
    y, g = train["yes_won"].to_numpy(), train["event_id"].to_numpy()
    out = test[["id", "event_id", "yes_won", "price_j7"]].copy()
    out["raw_price"] = test["price_j7"].to_numpy()
    recal = make_recalibration().fit(X_train[["logit_price_j7"]], y)
    out["recalibrated_price"] = recal.predict_proba(X_test[["logit_price_j7"]])[:, 1]
    out["logistic_simple"] = make_logistic_simple().fit(X_train, y).predict_proba(X_test)[:, 1]
    for name, model, grid in [("logistic_ridge", make_ridge(), RIDGE_GRID),
                              ("random_forest", make_random_forest(seed), RF_GRID),
                              ("gradient_boosting", make_gradient_boosting(seed), GB_GRID)]:
        best, _ = tune(model, grid, X_train, y, g, verbose=False)
        out[name] = best.predict_proba(X_test)[:, 1]
    out["committee"] = out[COMMITTEE].mean(axis=1)
    return out


def correction_model(X_train, y, groups, X_test, max_trees=400, n_splits=5, seed=42):
    """Gradient boosting started from the recalibrated price, which adds small corrections to it.

    Trees of depth 2, learning rate 0.05, half of the data per tree, at least 200 markets per leaf.
    The number of trees (0 to max_trees) is chosen by cross-validation grouped by event; with 0 trees
    the prediction is the recalibrated price. Returns the test predictions and the number of trees.
    """
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import GradientBoostingClassifier
    i_price = list(X_train.columns).index("logit_price_j7")

    def make(n):
        start = make_pipeline(ColumnTransformer([("price", "passthrough", [i_price])]), make_recalibration())
        return make_pipeline(SimpleImputer(strategy="median"),
                             GradientBoostingClassifier(init=start, n_estimators=n, learning_rate=0.05, max_depth=2,
                                                        subsample=0.5, min_samples_leaf=200, random_state=seed))

    scores = np.zeros(max_trees + 1)
    for tr, va in GroupKFold(n_splits=n_splits).split(X_train, y, groups):
        model = make(max_trees).fit(X_train.iloc[tr], y[tr])
        Xv = model[0].transform(X_train.iloc[va])
        gbc = model[-1]
        scores[0] += brier(y[va], gbc.init_.predict_proba(Xv)[:, 1])
        for k, pk in enumerate(gbc.staged_predict_proba(Xv), start=1):
            scores[k] += brier(y[va], pk[:, 1])
    best = int(np.argmin(scores))
    print(f"   trees chosen: {best} of at most {max_trees} (CV Brier {scores[best] / n_splits:.5f}; "
          f"with 0 trees {scores[0] / n_splits:.5f})")
    if best == 0:
        start = make_recalibration().fit(X_train[["logit_price_j7"]], y)
        return start.predict_proba(X_test[["logit_price_j7"]])[:, 1], best
    return make(best).fit(X_train, y).predict_proba(X_test)[:, 1], best


def bootstrap_brier(df, pred_cols, mask=None, reference="raw_price", n_boot=1000, seed=42):
    """Brier scores with 95% intervals from resampling events with replacement.

    df holds `event_id`, `yes_won` and one column of predictions per model.
    mask selects the markets to score (for example the uncertain zone); events are still the
    resampling unit. Returns one row per model: Brier, interval, and difference with `reference`
    (negative = better than the reference) with its interval.
    """
    d = df if mask is None else df[mask]
    events = d["event_id"].astype("category")
    codes = events.cat.codes.to_numpy()
    n_events = len(events.cat.categories)
    counts = np.bincount(codes, minlength=n_events)
    sq = {c: np.bincount(codes, weights=(d[c].to_numpy() - d["yes_won"].to_numpy()) ** 2, minlength=n_events)
          for c in pred_cols}

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_events, np.full(n_events, 1 / n_events), size=n_boot)
    total = weights @ counts
    boot = {c: (weights @ sq[c]) / total for c in pred_cols}

    rows = []
    for c in pred_cols:
        diff = boot[c] - boot[reference]
        rows.append({
            "model": c,
            "markets": int(counts.sum()),
            "brier": sq[c].sum() / counts.sum(),
            "brier_low": np.percentile(boot[c], 2.5),
            "brier_high": np.percentile(boot[c], 97.5),
            f"diff_vs_{reference}": (sq[c].sum() - sq[reference].sum()) / counts.sum(),
            "diff_low": np.percentile(diff, 2.5),
            "diff_high": np.percentile(diff, 97.5),
        })
    return pd.DataFrame(rows)


CALIBRATION_BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0]


def calibration_table(y, p, bins=CALIBRATION_BINS):
    """Mean predicted probability and observed share of Yes in each probability bin."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.cut(d["p"], bins=bins, include_lowest=True)
    return d.groupby("bin", observed=True).agg(markets=("y", "size"), mean_predicted=("p", "mean"),
                                              share_yes=("y", "mean")).reset_index()


# ---------------------------------------------------------------------------
# Gaussian mixture: types of markets from activity features (no price, no outcome)
# ---------------------------------------------------------------------------

GMM_FEATURES = ["log_volume_7d", "log_volume_30d", "log_volume_to_date", "trades_7d", "trades_30d",
                "active_days_7d", "active_days_30d", "days_since_last_trade", "volatility_30d",
                "age_days_j7", "duration_days"]


def fit_gmm_bic(X_train, max_components=8, seed=42):
    """Fit Gaussian mixtures with 1 to `max_components` groups on the training matrix and keep the lowest BIC.

    X_train must already be imputed and standardised (see gmm_preprocessor). Returns the best model
    and the table of BIC values.
    """
    from sklearn.mixture import GaussianMixture
    rows, best, best_bic = [], None, np.inf
    for k in range(1, max_components + 1):
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=seed).fit(X_train)
        bic = gm.bic(X_train)
        rows.append({"components": k, "bic": bic})
        if bic < best_bic:
            best, best_bic = gm, bic
    return best, pd.DataFrame(rows)


def gmm_preprocessor():
    """log(1 + x) of the GMM features (counts and days), median imputation and standardisation."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.impute import SimpleImputer
    return make_pipeline(FunctionTransformer(np.log1p), SimpleImputer(strategy="median"), StandardScaler())


def recalibration_by_group(df, group_col):
    """For each group: size, share of Yes, mean price, and the recalibrated-price fit (intercept, slope)."""
    from sklearn.linear_model import LogisticRegression
    rows = []
    for g, d in df.groupby(group_col):
        x = logit(d["price_j7"].to_numpy()).reshape(-1, 1)
        fit = LogisticRegression(C=1e6, max_iter=1000).fit(x, d["yes_won"]) if d["yes_won"].nunique() == 2 else None
        rows.append({group_col: g, "markets": len(d), "share_yes": d["yes_won"].mean(),
                     "mean_price": d["price_j7"].mean(),
                     "intercept": fit.intercept_[0] if fit else np.nan,
                     "slope": fit.coef_[0][0] if fit else np.nan})
    return pd.DataFrame(rows)


def recalibration_slope_ci(df, group_col, n_boot=1000, seed=42):
    """Recalibrated-price slope in each group with a 95% interval from a bootstrap of events.

    Each resample draws events with replacement (multinomial weights), so markets of the same
    event stay together. Slope 1 = calibrated price; below 1 = prices too extreme (favourite-longshot bias).
    """
    from sklearn.linear_model import LogisticRegression

    def slope(d, w=None):
        x = logit(d["price_j7"].to_numpy()).reshape(-1, 1)
        return LogisticRegression(C=1e6, max_iter=1000).fit(x, d["yes_won"], sample_weight=w).coef_[0][0]

    rng = np.random.default_rng(seed)
    rows = []
    for g in sorted(df[group_col].unique()):
        d = df[df[group_col] == g].reset_index(drop=True)
        events, idx = np.unique(d["event_id"], return_inverse=True)
        boots = []
        for _ in range(n_boot):
            w = rng.multinomial(len(events), np.ones(len(events)) / len(events))[idx]
            if d.loc[w > 0, "yes_won"].nunique() == 2:
                boots.append(slope(d, w))
        rows.append({group_col: g, "markets": len(d), "events": len(events), "slope": slope(d),
                     "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Robustness and extensions (06_robustness_extensions.ipynb)
# ---------------------------------------------------------------------------

TABLE_COLUMNS = ["id", "event_id", "question", "event_title", "created_at", "end_date", "cutoff_day",
                 "yes_won", "split", "trades_after_end", "days_after_end", "in_v1", "last_trade_day",
                 "price_j7", "days_since_last_trade", "log_volume_7d", "log_volume_30d", "log_volume_to_date",
                 "trades_7d", "trades_30d", "active_days_7d", "active_days_30d", "traders_7d",
                 "volatility_7d", "volatility_30d", "momentum_7d", "self_trade_share",
                 "age_days_j7", "duration_days", "topic", "n_markets_event"]


def build_horizon_table(m_clean, p, days_before, event_side, split_date):
    """Modelling table at another horizon, with the same steps as 04_build_table.ipynb.

    m_clean: markets after clean_markets. Features use only daily rows with day <= end day - days_before.
    Column names are kept (price_j7, age_days_j7, ...) so the same model code runs; they mean
    "at the reference date". Split: an event keeps its side from the J-7 table (`event_side`, a
    Series event_id -> "train"/"test"); other events are placed with the same J-7 split date.
    """
    m = add_cutoff(m_clean, days_before=days_before)
    first_day = p.groupby("market_id")["day"].min()
    m = m[m["id"].map(first_day) <= m["cutoff_day"]].copy()
    f = build_features(m, p)
    t = m.merge(f, on="id", how="left")
    t["days_since_last_trade"] = (t["cutoff_day"] - t["last_trade_day"]).dt.days
    t["age_days_j7"] = (t["cutoff_day"] - t["created_at"].dt.tz_convert(None).dt.normalize()).dt.days
    # clean_markets allows a first trade up to one day before creation, so the age can be -1: set it to 0
    # (1 market at J-14, none at J-7)
    t["age_days_j7"] = t["age_days_j7"].clip(lower=0)
    t["topic"] = [topic_from_text(q, e) for q, e in zip(t["question"], t["event_title"])]
    t["event_id"] = t["event_id"].fillna("market_" + t["id"])
    t["n_markets_event"] = t.groupby("event_id")["id"].transform("size")
    event_end = t.groupby("event_id")["end_date"].transform("max")
    side_by_date = np.where(event_end > split_date, "test", "train")
    t["split"] = t["event_id"].map(event_side).fillna(pd.Series(side_by_date, index=t.index))
    return t[TABLE_COLUMNS].reset_index(drop=True)


def extra_price_features(table, p):
    """Four extra features from the daily prices, using only days on or before cutoff_day.

    momentum_3d / momentum_30d: price at the reference date minus the last price at least 3 / 30 days earlier.
    price_range_30d: highest minus lowest daily closing price in the 30 days ending at the reference date.
    price_vs_mean_30d: price at the reference date minus the mean daily closing price over those 30 days.
    """
    pp = p.merge(table[["id", "cutoff_day"]], left_on="market_id", right_on="id", how="inner")
    pp = pp[pp["day"] <= pp["cutoff_day"]].sort_values(["id", "day"])
    days = (pp["cutoff_day"] - pp["day"]).dt.days
    last = pp.groupby("id")["last_price"].last()
    out = pd.DataFrame(index=last.index)
    out["momentum_3d"] = last - pp[days >= 3].groupby("id")["last_price"].last()
    out["momentum_30d"] = last - pp[days >= 30].groupby("id")["last_price"].last()
    w = pp[days < 30].groupby("id")["last_price"]
    out["price_range_30d"] = w.max() - w.min()
    out["price_vs_mean_30d"] = last - w.mean()
    return table[["id"]].merge(out.reset_index(), on="id", how="left").drop(columns="id")


def event_price_features(table, m_clean, p):
    """Prices of the other markets of the same event, each taken at THIS market's reference date.

    Sibling markets come from the cleaned market list (m_clean). For each market i and sibling j, the
    sibling price is j's last daily closing price on or before i's cutoff_day (no information after it).
    Returns: n_siblings_priced, event_price_sum (own price + sibling prices), price_share_event
    (own price / event_price_sum) and price_rank_event (1 = highest price in the event).
    """
    own = table[["id", "event_id", "cutoff_day", "price_j7"]]
    sib = m_clean[["id", "event_id"]].dropna().rename(columns={"id": "sib_id"})
    pairs = own.merge(sib, on="event_id")
    pairs = pairs[pairs["id"] != pairs["sib_id"]].copy()
    pairs["cutoff_day"] = pairs["cutoff_day"].astype("datetime64[ns]")
    pairs = pairs.sort_values("cutoff_day")
    prices = p[["market_id", "day", "last_price"]].rename(columns={"market_id": "sib_id"})
    prices["day"] = prices["day"].astype("datetime64[ns]")
    prices = prices.sort_values("day")
    pairs = pd.merge_asof(pairs, prices, left_on="cutoff_day", right_on="day", by="sib_id", direction="backward")
    pairs = pairs.dropna(subset=["last_price"])
    pairs["higher"] = (pairs["last_price"] > pairs["price_j7"]).astype(int)
    agg = pairs.groupby("id").agg(n_siblings_priced=("sib_id", "size"), sib_sum=("last_price", "sum"),
                                  n_higher=("higher", "sum"))
    out = own[["id", "price_j7"]].merge(agg.reset_index(), on="id", how="left").fillna(
        {"n_siblings_priced": 0, "sib_sum": 0, "n_higher": 0})
    out["event_price_sum"] = out["price_j7"] + out["sib_sum"]
    out["price_share_event"] = (out["price_j7"] / out["event_price_sum"]).where(out["event_price_sum"] > 0)
    out["price_rank_event"] = 1 + out["n_higher"]
    return out[["n_siblings_priced", "event_price_sum", "price_share_event", "price_rank_event"]]
