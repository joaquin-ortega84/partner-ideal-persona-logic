"""
Ideal Persona model (XGBoost)
=============================

Inputs  : Title, Job Level, Account Type (optional: Title (Local) for Japan rows)
Targets : 7 binary persona columns (multi-label)
Model   : TF-IDF character n-grams on the title + one-hot job level / account type
          -> one XGBoost classifier per persona

Labels come from the existing rules module (default: persona_rules.py), run once at
training time. Every persona that qualifies is labeled 1 (not only the first by
priority). Each unique title/level is replicated across the four account-type
buckets so the model sees the same title with different account types and learns
the Partner / Potential Partner gate.

Outputs : "Ideal Persona" (True/False) and "Persona Type". Both come from the seven
          persona columns, so they never disagree: Persona Type is the highest-priority
          persona that passes its threshold, Ideal Persona is True when there is one.
          Thresholds are tuned so the final Ideal Persona hits --min-precision.

Usage
-----
  python persona_model.py label --input data.csv --output review.csv --sample 1500
  (review review.csv by hand, then use it as --golden)

  python persona_model.py train \
      --input data.csv --model-out persona_model.joblib \
      [--golden review.csv] [--min-precision 0.95]

  python persona_model.py test --model persona_model.joblib --golden review.csv \
      [--errors-out errors.csv]

  python persona_model.py predict \
      --input new_contacts.csv --output tagged.csv --model persona_model.joblib \
      [--keep-probs] [--all-personas]

Column names (override with flags):
  --title-col "Title"  --level-col "Job Level"
  --account-type-col "Account Type"  --region-col "Activity Region L2"
  --local-title-col "Title (Local)"   (optional)

Golden file (optional, human reviewed): same input columns plus one 0/1 column per
persona named as in PERSONAS below. Used for evaluation only; its titles are removed
from the training data.
"""

import argparse
import importlib
import sys
import time
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.base import clone
from xgboost import XGBClassifier

try:
    from tqdm import tqdm          # progress bars: pip install tqdm
except ImportError:                # the script still works without them
    class tqdm:                    # minimal stand-in that shows nothing
        def __init__(self, iterable=None, **kwargs):
            self.iterable = iterable
        def __iter__(self):
            return iter(self.iterable)
        def update(self, n=1):
            pass
        def set_description(self, desc):
            pass
        def close(self):
            pass

try:
    from xgboost.callback import TrainingCallback

    class _TreeBar(TrainingCallback):
        """Advances the progress bar by one for every tree XGBoost builds."""
        def __init__(self, bar):
            self.bar = bar

        def after_iteration(self, model, epoch, evals_log):
            self.bar.update(1)
            return False
except ImportError:
    _TreeBar = None

# ---------------------------------------------------------------------------
# Config (policy lives here, not in the model)
# ---------------------------------------------------------------------------

PERSONAS = [
    "it_leadership", "dex", "alliance_partnerships", "offering_portfolio",
    "service_delivery", "client_sales", "architect",
]

# Highest priority first. Same order as PERSONA_PRIORITY in the rules module.
PRIORITY = [
    "architect", "client_sales", "alliance_partnerships", "offering_portfolio",
    "dex", "it_leadership", "service_delivery",
]

GATED = {"alliance_partnerships", "offering_portfolio", "client_sales"}
PARTNER_BUCKETS = {"partner", "potential partner"}
ACCOUNT_BUCKETS = ["partner", "potential partner", "other", "missing"]
DIRECTOR_AND_ABOVE = {"Executive", "Vice President", "Senior Director", "Director"}

# Model persona -> persona names used by the rules module
RULE_NAMES = {
    "architect": ["Architects"],
    "client_sales": ["Client Sales"],
    "alliance_partnerships": ["Alliance & Partnerships"],
    "offering_portfolio": ["Offering & Portfolio"],
    "dex": ["DEX Leadership", "DEX Managers"],
    "service_delivery": ["Senior Service Delivery"],
    "it_leadership": ["IT Leadership"],
}
RULE_TO_MODEL = {r: m for m, rs in RULE_NAMES.items() for r in rs}

# Output name for each model persona (DEX is split by level in persona_type_name)
OUTPUT_NAMES = {
    "architect": "Architects",
    "client_sales": "Client Sales",
    "alliance_partnerships": "Alliance & Partnerships",
    "offering_portfolio": "Offering & Portfolio",
    "service_delivery": "Senior Service Delivery",
    "it_leadership": "IT Leadership",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def is_blank(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == ""


def normalize_account(a) -> str:
    if is_blank(a):
        return "missing"
    a = str(a).strip().lower()
    # "missing" passes through so the augmentation bucket of that name is kept distinct
    return a if (a in PARTNER_BUCKETS or a == "missing") else "other"


def normalize_level(raw, aliases) -> str:
    if is_blank(raw):
        return "Unknown"
    s = str(raw).strip().lower()
    if s in ("nan", "none", "(blank)"):
        return "Unknown"
    return aliases.get(s, "Unknown")


_T0 = time.time()


def log(msg: str) -> None:
    """Progress line with seconds since the script started."""
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


def describe_input(df: pd.DataFrame, cols, aliases) -> None:
    """What the model will actually see: sizes, blanks, and values the script does not recognize."""
    titles = df[cols.title]
    blank = titles.isna() | (titles.astype(str).str.strip() == "")
    log(f"Input: {len(df):,} rows, {titles[~blank].astype(str).str.lower().nunique():,} unique titles, "
        f"{int(blank.sum()):,} blank titles (skipped)")

    lv = df[cols.level].map(lambda v: normalize_level(v, aliases))
    print(f"  Job Level after normalizing : {lv.value_counts().to_dict()}")
    raw = df[cols.level].astype(str).str.strip()
    unk = raw[(lv == "Unknown") & df[cols.level].notna() & (raw != "")]
    if len(unk):
        print(f"  !! Job Level values NOT in LEVEL_ALIASES (treated as Unknown): "
              f"{unk.value_counts().head(10).to_dict()}")

    ac = df[cols.account].map(normalize_account)
    print(f"  Account Type buckets        : {ac.value_counts().to_dict()}")
    other = df[cols.account][ac == "other"].astype(str).str.strip().str.lower()
    if len(other):
        print(f"  Raw Account Type values bucketed as 'other': {other.value_counts().head(10).to_dict()}")

    if cols.region and cols.region in df.columns:
        print(f"  Region (top 5)              : {df[cols.region].value_counts().head(5).to_dict()}")


def print_top_features(model, k: int = 8) -> None:
    """The title n-grams and fields each persona model leans on most."""
    names = model.named_steps["features"].get_feature_names_out()
    print("\nTop features per persona (what the model looks at):")
    for p, est in zip(PERSONAS, model.named_steps["clf"].estimators_):
        imp = np.asarray(est.feature_importances_)
        top = [i for i in np.argsort(imp)[::-1][:k] if imp[i] > 0]
        print(f"  {p:<22} " + ", ".join(repr(names[i].split("__", 1)[-1]) for i in top))


def read_table(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp932")


def load_logic(module_name: str):
    sys.path.insert(0, ".")
    return importlib.import_module(module_name)


# ---------------------------------------------------------------------------
# Labels from the rules module (every persona that qualifies, not just the first)
# ---------------------------------------------------------------------------

def eligible_rule_personas(fl, title, raw_level, region, account_type, local_title) -> set:
    out = set()
    if fl.title_excluded(title):
        return out
    japan = fl.is_japan(region)
    jp_text = local_title if not fl.is_blank_text(local_title) else title
    if japan and fl.japanese_title_excluded(jp_text):
        return out

    level = fl.normalize_job_level(raw_level)
    for persona in fl.PERSONA_PRIORITY:
        if not fl.persona_allowed(persona, account_type):
            continue
        if not fl.title_matches(title, persona) or level not in fl.PERSONA_JOB_LEVELS[persona]:
            continue
        required = fl.EXTRA_TITLE_REQUIREMENT.get((persona, level))
        if required and not any(fl.title_contains_word(title, w) for w in required):
            continue
        out.add(persona)

    # Japanese fallback mirrors the rules module: only when the English pass found nothing
    if not out and japan:
        jp_level = level
        if fl.is_blank_job_level(raw_level):
            jp_level = fl.japanese_title_level(jp_text)
        for persona in fl.PERSONA_PRIORITY:
            if persona not in fl.JAPANESE_PERSONA_KEYWORDS:
                continue
            if not fl.persona_allowed(persona, account_type):
                continue
            if not fl.japanese_title_matches(jp_text, persona):
                continue
            if jp_level not in fl.PERSONA_JOB_LEVELS[persona]:
                continue
            out.add(persona)
    return out


def label_row(fl, title, raw_level, region, account_type, local_title) -> dict:
    rule_personas = eligible_rule_personas(fl, title, raw_level, region, account_type, local_title)
    model_personas = {RULE_TO_MODEL[p] for p in rule_personas if p in RULE_TO_MODEL}
    return {p: int(p in model_personas) for p in PERSONAS}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def make_features(df: pd.DataFrame, cols, aliases) -> pd.DataFrame:
    """Model inputs: text (title [+ local title]), job_level, account_type."""
    title = df[cols.title].fillna("").astype(str).str.strip()
    if cols.local and cols.local in df.columns:
        local = df[cols.local].fillna("").astype(str).str.strip()
        text = (title + " " + local).str.strip()
    else:
        text = title
    level_src = df[cols.level] if cols.level in df.columns else pd.Series([None] * len(df), index=df.index)
    acct_src = df[cols.account] if cols.account in df.columns else pd.Series([None] * len(df), index=df.index)
    return pd.DataFrame({
        "text": text,
        "job_level": level_src.map(lambda v: normalize_level(v, aliases)),
        "account_type": acct_src.map(normalize_account),
    }, index=df.index)


def build_training_data(df: pd.DataFrame, cols, fl, max_titles: int = 0):
    """Unique (title, level, region, local title) x 4 account buckets, labeled by the rules.
    max_titles > 0 keeps only that many unique titles (random, fixed seed) for quick test runs."""
    base_cols = [c for c in (cols.title, cols.level, cols.region, cols.local)
                 if c and c in df.columns]
    base = df[base_cols].copy()
    base = base[base[cols.title].notna() & (base[cols.title].astype(str).str.strip() != "")]
    base = base.drop_duplicates().reset_index(drop=True)

    if max_titles:
        key = base[cols.title].astype(str).str.strip().str.lower()
        all_titles = key.unique()
        if len(all_titles) > max_titles:
            keep = set(pd.Series(all_titles).sample(max_titles, random_state=42))
            base = base[key.isin(keep)].reset_index(drop=True)
            log(f"QUICK RUN: using {max_titles:,} of {len(all_titles):,} unique titles")

    data = base.merge(pd.DataFrame({cols.account: ACCOUNT_BUCKETS}), how="cross")

    def get(r, col):
        return r.get(col) if col and col in data.columns else None

    rows = [
        label_row(fl, r[cols.title], get(r, cols.level), get(r, cols.region),
                  r[cols.account], get(r, cols.local))
        for r in tqdm(data.to_dict("records"), desc="Labeling training rows", unit="row")
    ]
    labels = pd.DataFrame(rows, index=data.index)
    X = make_features(data, cols, fl.LEVEL_ALIASES)
    return X, labels


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_pipeline(min_df: int = 2, n_estimators: int = 300, max_features=None) -> Pipeline:
    features = ColumnTransformer([
        ("title", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                  lowercase=True, min_df=min_df,
                                  max_features=max_features), "text"),
        ("cats", OneHotEncoder(handle_unknown="ignore"), ["job_level", "account_type"]),
    ])
    clf = MultiOutputClassifier(XGBClassifier(
        n_estimators=n_estimators, learning_rate=0.05, max_depth=6,
        tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=42,
    ))
    return Pipeline([("features", features), ("clf", clf)])


def fit_model(X: pd.DataFrame, Y: pd.DataFrame, min_df: int = 2,
              n_estimators: int = 300, max_features=None) -> Pipeline:
    """Same model as build_pipeline, fitted one persona at a time so progress can be shown."""
    pipe = build_pipeline(min_df, n_estimators, max_features)
    features = pipe.named_steps["features"]
    log("Building title n-gram features...")
    Xt = features.fit_transform(X)
    log(f"Feature matrix: {Xt.shape[0]:,} rows x {Xt.shape[1]:,} columns")
    base = pipe.named_steps["clf"].estimator
    n_trees = base.get_params()["n_estimators"]
    estimators = []
    bar = tqdm(total=len(PERSONAS) * n_trees, desc="Training", unit="tree")
    for i, p in enumerate(PERSONAS, 1):
        bar.set_description(f"Training {p} ({i}/{len(PERSONAS)})")
        est = clone(base)
        try:                                   # per-tree progress; optional, never blocks training
            est.set_params(callbacks=[_TreeBar(bar)])
            est.fit(Xt, Y[p])
        except Exception:
            est = clone(base)
            est.fit(Xt, Y[p])
            bar.update(n_trees)
        try:
            est.set_params(callbacks=None)     # the bar can't be saved with the model
        except Exception:
            pass
        estimators.append(est)
        log(f"Trained {p} ({i}/{len(PERSONAS)})")
    bar.close()
    clf = MultiOutputClassifier(base)
    clf.estimators_ = estimators
    return Pipeline([("features", features), ("clf", clf)])


def predict_probs(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    Xt = model.named_steps["features"].transform(X)
    estimators = model.named_steps["clf"].estimators_
    return pd.DataFrame(
        {p: est.predict_proba(Xt)[:, 1] for p, est in zip(PERSONAS, estimators)},
        index=X.index,
    )


def tune_thresholds_joint(probs: pd.DataFrame, Y: pd.DataFrame, X: pd.DataFrame,
                          min_precision: float, passes: int = 3) -> dict:
    """One threshold per persona, chosen so the FINAL Ideal Persona (any persona passes,
    with the account-type gate applied) reaches min_precision with the highest recall.
    Simple coordinate search on the validation set."""
    y_any = Y.max(axis=1).values.astype(bool)
    partner = X["account_type"].isin(PARTNER_BUCKETS).values
    P = {p: probs[p].values for p in PERSONAS}
    th = {p: 0.5 for p in PERSONAS}

    def final_pred(th):
        pred = np.zeros(len(y_any), dtype=bool)
        for p in PERSONAS:
            h = P[p] >= th[p]
            pred |= (h & partner) if p in GATED else h
        return pred

    def score(th):
        pred = final_pred(th)
        tp = int((pred & y_any).sum())
        precision = tp / pred.sum() if pred.sum() else 1.0
        recall = tp / y_any.sum() if y_any.sum() else 0.0
        # Meeting the precision target always beats missing it; then more recall wins.
        return (1.0 + recall) if precision >= min_precision else precision

    best = score(th)
    for _ in range(passes):
        for p in PERSONAS:
            cands = np.unique(np.concatenate(
                [[0.5], np.quantile(P[p], np.linspace(0.5, 0.999, 60))]))
            cands = cands[(cands >= 0.05) & (cands <= 0.99)]
            for t in sorted(cands, reverse=True):   # ties keep the stricter threshold
                trial = {**th, p: float(t)}
                s = score(trial)
                if s > best + 1e-12:
                    best, th = s, trial
    return th


def type_from_matrix(pred: pd.DataFrame) -> pd.Series:
    """Highest-priority persona per row ('' when none) from a 0/1 persona matrix."""
    out = pd.Series("", index=pred.index, dtype=object)
    for p in reversed(PRIORITY):                      # lowest priority first, so the top one wins
        out[pred[p].astype(bool)] = p
    return out


# ---------------------------------------------------------------------------
# Decision layer (config, not learned)
# ---------------------------------------------------------------------------

def persona_type_name(model_persona: str, job_level: str) -> str:
    if model_persona == "dex":
        return "DEX Leadership" if job_level in DIRECTOR_AND_ABOVE else "DEX Managers"
    return OUTPUT_NAMES[model_persona]


def decide(probs: pd.DataFrame, X: pd.DataFrame, thresholds: dict):
    """Returns (persona_type Series, is_ideal Series, mask_fired count, hits DataFrame)."""
    hits = probs.ge(pd.Series(thresholds)[probs.columns])
    partner = X["account_type"].isin(PARTNER_BUCKETS)
    fired = 0
    for p in GATED:
        before = hits[p].copy()
        hits[p] = hits[p] & partner          # safety mask: gate is enforced after the model
        fired += int((before & ~hits[p]).sum())

    def pick(i):
        for p in PRIORITY:
            if hits.at[i, p]:
                return persona_type_name(p, X.at[i, "job_level"])
        return ""

    persona_type = pd.Series([pick(i) for i in X.index], index=X.index)
    return persona_type, persona_type != "", fired, hits


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def apply_mask(pred: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Safety rule: gated personas are forced to 0 unless the account is a partner type."""
    pred = pred.copy()
    partner = X["account_type"].isin(PARTNER_BUCKETS).astype(int)
    for p in GATED:
        pred[p] = pred[p] * partner
    return pred


def evaluate(model, X, Y, thresholds, name: str, mask: bool = False, types: bool = False):
    probs = predict_probs(model, X)
    pred = probs.ge(pd.Series(thresholds)[probs.columns]).astype(int)
    if mask:
        pred = apply_mask(pred, X)
    print_report(X, Y, pred, name, types=types)
    return probs, pred


def print_final_report(Y, pred, with_types: bool):
    """The two output fields: Ideal Persona (True/False) and Persona Type."""
    true_any = Y.max(axis=1).astype(int)
    pred_any = pred.max(axis=1).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(
        true_any, pred_any, average="binary", zero_division=0)
    print(f"\nIdeal Persona (True/False): precision {pr:.3f}  recall {rc:.3f}  f1 {f1:.3f}  "
          f"true={int(true_any.sum())}  predicted={int(pred_any.sum())}")
    if not with_types:
        return
    t_true, t_pred = type_from_matrix(Y), type_from_matrix(pred)
    both = (true_any == 1) & (pred_any == 1)
    acc = (t_true[both] == t_pred[both]).mean() if both.any() else float("nan")
    print(f"Persona Type accuracy where Ideal Persona is correctly True: {acc:.3f} (n={int(both.sum())})")
    ct = pd.crosstab(t_true.replace("", "none"), t_pred.replace("", "none"),
                     rownames=["true type"], colnames=["predicted type"])
    print(ct.to_string())


def print_report(X, Y, pred, name: str, types: bool = False):
    print(f"\n=== {name} ({len(X)} rows) ===")
    print(f"{'persona':<24}{'precision':>10}{'recall':>9}{'f1':>7}{'support':>9}")
    for p in PERSONAS:
        pr, rc, f1, _ = precision_recall_fscore_support(
            Y[p], pred[p], average="binary", zero_division=0)
        print(f"{p:<24}{pr:>10.3f}{rc:>9.3f}{f1:>7.3f}{int(Y[p].sum()):>9}")

    any_true = Y.max(axis=1)
    any_pred = pred.max(axis=1)
    print("\nAny persona, by account type:")
    for acct, idx in X.groupby("account_type").groups.items():
        pr, rc, _, _ = precision_recall_fscore_support(
            any_true.loc[idx], any_pred.loc[idx], average="binary", zero_division=0)
        print(f"  {acct:<18} precision {pr:.3f}  recall {rc:.3f}  n={len(idx)}")
    print_final_report(Y, pred, with_types=types)


def flip_test(model, X, thresholds):
    """Partner rows the model tags with a gated persona: flip the account type and
    check the persona turns off WITHOUT the safety mask. Want 0 still on."""
    probs = predict_probs(model, X)
    hits = probs.ge(pd.Series(thresholds)[probs.columns])
    partner = X["account_type"].isin(PARTNER_BUCKETS)
    print("\nFlip test (share of gated positives still ON after account type -> other / missing):")
    for p in sorted(GATED):
        idx = X.index[partner & hits[p]]
        if len(idx) == 0:
            print(f"  {p:<24} no positives in this set")
            continue
        result = []
        for bucket in ("other", "missing"):
            X2 = X.loc[idx].copy()
            X2["account_type"] = bucket
            still_on = (predict_probs(model, X2)[p] >= thresholds[p]).mean()
            result.append(f"{bucket}: {still_on:.1%}")
        print(f"  {p:<24} n={len(idx):<6} " + "  ".join(result))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_label(args, cols):
    """Label real rows with the rules. The output is the file to review and correct by hand;
    after review it becomes the golden set used by train (--golden) and test (--golden)."""
    fl = load_logic(args.logic_module)
    df = read_table(args.input)
    missing = [c for c in (cols.title, cols.level, cols.account) if c not in df.columns]
    if missing:
        raise SystemExit(f"Column(s) not found in input: {missing}")
    log(f"Read {args.input}")
    describe_input(df, cols, fl.LEVEL_ALIASES)
    df = df[df[cols.title].notna() & (df[cols.title].astype(str).str.strip() != "")]
    df = df.reset_index(drop=True)

    def get(r, col):
        return r.get(col) if col and col in df.columns else None

    log(f"Labeling {len(df):,} rows with the rules...")
    labels = pd.DataFrame([
        label_row(fl, r[cols.title], get(r, cols.level), get(r, cols.region),
                  r[cols.account], get(r, cols.local))
        for r in tqdm(df.to_dict("records"), desc="Labeling rows", unit="row")
    ])
    out = pd.concat([df, labels], axis=1)
    out["rule_persona_type"] = [
        fl.tag_contact(r[cols.title], get(r, cols.level), get(r, cols.region),
                       r[cols.account], get(r, cols.local))[0]
        for r in tqdm(df.to_dict("records"), desc="Rule Persona Type", unit="row")
    ]
    out["label_source"] = "rules"

    any_pos = labels.max(axis=1)
    acct = df[cols.account].map(normalize_account)
    excluded = sum(1 for t in df[cols.title] if fl.title_excluded(t))
    log(f"Rule labels done: {int(any_pos.sum()):,} of {len(df):,} rows have at least one persona "
        f"({any_pos.mean():.1%}); {excluded:,} rows hit an exclusion keyword")
    print("\nRows per persona, by account type (partner-only personas should be 0 elsewhere):")
    print(pd.concat([labels, acct.rename("account")], axis=1)
          .groupby("account").sum().T.assign(total=labels.sum()).to_string())

    if args.sample and args.sample < len(out):
        # Review set: unique titles, half rule-positive and half rule-negative, so the
        # rare personas are not drowned out by the many negatives.
        out["_key"] = out[cols.title].astype(str).str.strip().str.lower()
        out = out.drop_duplicates("_key")
        pos = out[labels.loc[out.index].max(axis=1) == 1]
        neg = out[labels.loc[out.index].max(axis=1) == 0]
        n_pos = min(len(pos), args.sample // 2)
        n_neg = min(len(neg), args.sample - n_pos)
        out = pd.concat([pos.sample(n_pos, random_state=42),
                         neg.sample(n_neg, random_state=42)]).drop(columns="_key")
        out = out.sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"\nSampled {len(out)} unique titles for review "
              f"({n_pos} rule-positive, {n_neg} rule-negative).")

    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Labeled file written to: {args.output}")
    print("Review the 0/1 persona columns, fix mistakes by hand, set label_source to 'human' "
          "for reviewed rows, then pass the file as --golden.")


def cmd_test(args, cols):
    fl = load_logic(args.logic_module)
    art = joblib.load(args.model)
    g = read_table(args.golden)
    missing = [c for c in (cols.title, cols.level, cols.account) if c not in g.columns]
    absent = [p for p in PERSONAS if p not in g.columns]
    if missing or absent:
        raise SystemExit(f"Golden file is missing columns: {missing + absent}")
    g = g[g[cols.title].notna()].reset_index(drop=True)
    X = make_features(g, cols, art["level_aliases"])
    Y = g[PERSONAS].fillna(0).astype(int)
    th = art["thresholds"]
    log(f"Golden file: {len(g):,} rows. Human-labeled positives per persona: "
        f"{Y.sum().to_dict()}")
    print("Account Type buckets in golden file:", X["account_type"].value_counts().to_dict())
    print("Thresholds in the model:", {k: round(v, 3) for k, v in th.items()})

    # 1. The current rules against the human labels (the bar the model has to beat)
    def get(r, col):
        return r.get(col) if col and col in g.columns else None
    rules_pred = pd.DataFrame([
        label_row(fl, r[cols.title], get(r, cols.level), get(r, cols.region),
                  r[cols.account], get(r, cols.local))
        for r in tqdm(g.to_dict("records"), desc="Rules on golden rows", unit="row")
    ])
    print_report(X, Y, rules_pred, "BASELINE: current rules vs golden labels")

    # 2. The model alone, and the model plus the safety mask (what production would output)
    probs, pred_raw = evaluate(art["model"], X, Y, th, "MODEL alone vs golden labels")
    probs, pred = evaluate(art["model"], X, Y, th, "MODEL + safety mask vs golden labels",
                           mask=True, types=True)
    flip_test(art["model"], X, th)

    # 3. Errors for review
    wrong = (pred != Y).any(axis=1)
    err = g[wrong].copy()
    for p in PERSONAS:
        err[f"true_{p}"] = Y.loc[wrong, p]
        err[f"pred_{p}"] = pred.loc[wrong, p]
        err[f"prob_{p}"] = probs.loc[wrong, p].round(4)
    err["rules_agree_with_model"] = (rules_pred.loc[wrong] == pred.loc[wrong]).all(axis=1)
    rules_wrong = (rules_pred != Y).any(axis=1)
    log(f"Rows with at least one wrong persona: model {int(wrong.sum())}, "
        f"rules {int(rules_wrong.sum())}, both {int((wrong & rules_wrong).sum())} "
        f"(of {len(g)} golden rows)")
    t_true, t_pred = type_from_matrix(Y), type_from_matrix(pred)
    show = g.loc[wrong, [c for c in (cols.title, cols.level, cols.account) if c in g.columns]].copy()
    show["true type"] = t_true[wrong].replace("", "none")
    show["predicted type"] = t_pred[wrong].replace("", "none")
    show["rules wrong too"] = rules_wrong[wrong]
    print("\nFirst wrong rows (the full list goes to --errors-out):")
    print(show.head(15).to_string())
    if args.errors_out:
        err.to_csv(args.errors_out, index=False, encoding="utf-8-sig")
        print(f"Errors written to: {args.errors_out}")


def cmd_train(args, cols):
    fl = load_logic(args.logic_module)
    df = read_table(args.input)
    missing = [c for c in (cols.title, cols.level, cols.account) if c not in df.columns]
    if missing:
        raise SystemExit(f"Column(s) not found in input: {missing}")

    log(f"Read {args.input}")
    describe_input(df, cols, fl.LEVEL_ALIASES)
    log("Labeling every unique title/level x 4 account types with the rules (can take a while)...")
    if args.quick:
        args.max_titles = args.max_titles or 3000
        args.n_estimators = min(args.n_estimators, 100)
        args.max_features = args.max_features or 5000
        log(f"--quick: max {args.max_titles:,} titles, {args.n_estimators} trees per model, "
            f"{args.max_features:,} title n-grams")
    X, Y = build_training_data(df, cols, fl, args.max_titles)
    log(f"Training table: {len(X):,} rows = {X['text'].str.lower().nunique():,} unique titles "
        f"(x job level / region variants) x {len(ACCOUNT_BUCKETS)} account types")

    golden_X = golden_Y = None
    if args.golden:
        g = read_table(args.golden)
        absent = [p for p in PERSONAS if p not in g.columns]
        if absent:
            raise SystemExit(f"Golden file is missing persona columns: {absent}")
        g = g[g[cols.title].notna()].reset_index(drop=True)
        golden_X = make_features(g, cols, fl.LEVEL_ALIASES)
        golden_Y = g[PERSONAS].fillna(0).astype(int)
        keep = ~X["text"].str.lower().isin(set(golden_X["text"].str.lower()))
        n_titles_total = X["text"].str.lower().nunique()
        n_titles_kept = X.loc[keep, "text"].str.lower().nunique()
        print(f"Golden titles removed from training: {n_titles_total - n_titles_kept} of "
              f"{n_titles_total} unique titles; {n_titles_kept} left for training.")
        if n_titles_kept < 50:
            raise SystemExit(
                f"Only {n_titles_kept} unique titles are left for training after removing the "
                f"golden titles. Use a smaller golden file or more training data.")
        X, Y = X[keep], Y[keep]

    X, Y = X.reset_index(drop=True), Y.reset_index(drop=True)
    groups = X["text"].str.lower()

    # Split by unique title: 70% train, 15% validation (thresholds), 15% test
    s1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    tr, rest = next(s1.split(X, groups=groups))
    s2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    va_rel, te_rel = next(s2.split(X.iloc[rest], groups=groups.iloc[rest]))
    va, te = rest[va_rel], rest[te_rel]

    for p in PERSONAS:
        if Y.loc[tr, p].nunique() < 2:
            raise SystemExit(f"Persona '{p}' has only one class in the training split; "
                             f"check the labels or the input data.")

    log(f"Split by title -> train {len(tr):,} rows / {groups.iloc[tr].nunique():,} titles | "
        f"validation {len(va):,} / {groups.iloc[va].nunique():,} | test {len(te):,} / {groups.iloc[te].nunique():,}")
    print("\nPositives per persona, by account type (training table):")
    print(pd.concat([Y, X["account_type"]], axis=1)
          .groupby("account_type").sum().T.assign(total=Y.sum()).to_string())

    log("Fitting TF-IDF + one XGBoost model per persona...")
    model = fit_model(X.iloc[tr], Y.iloc[tr], args.min_df, args.n_estimators, args.max_features)
    n_ngrams = len(model.named_steps["features"].named_transformers_["title"].vocabulary_)
    log(f"Fitted. Features: {n_ngrams:,} title n-grams + job level + account type one-hots")

    val_probs = predict_probs(model, X.iloc[va])
    # One threshold per persona, tuned so the FINAL Ideal Persona True/False hits --min-precision
    thresholds = tune_thresholds_joint(val_probs, Y.iloc[va], X.iloc[va], args.min_precision)
    log("Thresholds tuned on the validation split: " +
        str({k: round(v, 3) for k, v in thresholds.items()}))
    val_pred = apply_mask(val_probs.ge(pd.Series(thresholds)[val_probs.columns]).astype(int),
                          X.iloc[va])
    print("Validation result at these thresholds (they were tuned here, so this is optimistic):")
    print_final_report(Y.iloc[va], val_pred, with_types=False)

    evaluate(model, X.iloc[te], Y.iloc[te], thresholds,
             "Test split (labels from rules, with safety mask)", mask=True, types=True)
    flip_test(model, X.iloc[te], thresholds)
    if golden_X is not None:
        evaluate(model, golden_X, golden_Y, thresholds,
                 "Golden set (human labels, with safety mask)", mask=True, types=True)
        flip_test(model, golden_X, thresholds)

    print_top_features(model)

    joblib.dump({
        "model": model,
        "thresholds": thresholds,
        "level_aliases": fl.LEVEL_ALIASES,
        "personas": PERSONAS,
    }, args.model_out)
    print(f"\nModel saved to {args.model_out}")


def cmd_predict(args, cols):
    art = joblib.load(args.model)
    df = read_table(args.input)
    missing = [c for c in (cols.title, cols.level, cols.account) if c not in df.columns]
    if missing:
        raise SystemExit(f"Column(s) not found in input: {missing}")

    log(f"Read {args.input}")
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=42).reset_index(drop=True)
        log(f"Using a random sample of {args.sample:,} rows (fixed seed, so reruns give the same rows)")
    describe_input(df, cols, art["level_aliases"])
    X = make_features(df, cols, art["level_aliases"])
    blank = X["text"] == ""
    log(f"Scoring {int((~blank).sum()):,} rows with the model...")
    probs = pd.DataFrame(0.0, index=X.index, columns=PERSONAS)
    todo = X.index[~blank]
    for start in tqdm(range(0, len(todo), 50_000), desc="Scoring (50k rows per step)", unit="step"):
        idx = todo[start:start + 50_000]
        probs.loc[idx] = predict_probs(art["model"], X.loc[idx]).values

    persona_type, is_ideal, fired, hits = decide(probs, X, art["thresholds"])
    out = df.copy()
    out["Persona Type"] = persona_type
    out["Ideal Persona"] = is_ideal
    if args.all_personas:
        out["All Matching Personas"] = [
            "; ".join(persona_type_name(p, X.at[i, "job_level"])
                      for p in PRIORITY if hits.at[i, p])
            for i in X.index
        ]
    if args.keep_probs:
        for p in PERSONAS:
            out[f"prob_{p}"] = probs[p].round(4)

    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    log(f"Processed {len(out):,} contacts -> {int(is_ideal.sum()):,} tagged Ideal Persona "
        f"({is_ideal.mean():.1%}).")
    print("\nPersona Type by account type:")
    print(pd.crosstab(persona_type.replace("", "None"), X["account_type"],
                      rownames=["Persona Type"], colnames=["account type"],
                      margins=True, margins_name="total").to_string())
    print(f"Safety mask overrode the model {fired} time(s) (should stay near 0).")
    print(f"Output written to: {args.output}")


def main():
    ap = argparse.ArgumentParser(description="Ideal Persona XGBoost model")
    sub = ap.add_subparsers(dest="command", required=True)

    def add_common(p, need_input=True):
        p.add_argument("--input", required=need_input)
        p.add_argument("--title-col", default="Title")
        p.add_argument("--level-col", default="Job Level")
        p.add_argument("--account-type-col", default="Account Type")
        p.add_argument("--region-col", default="Activity Region L2")
        p.add_argument("--local-title-col", default=None)

    t = sub.add_parser("train")
    add_common(t)
    t.add_argument("--model-out", default="persona_model.joblib")
    t.add_argument("--golden", default=None, help="Human-reviewed evaluation file")
    t.add_argument("--logic-module", default="persona_rules",
                   help="Python module with the rules (without .py)")
    t.add_argument("--min-precision", type=float, default=0.95)
    t.add_argument("--min-df", type=int, default=2)
    t.add_argument("--max-titles", type=int, default=0,
                   help="Train on only N random unique titles (for quick test runs)")
    t.add_argument("--n-estimators", type=int, default=300,
                   help="Trees per persona model (fewer = faster)")
    t.add_argument("--max-features", type=int, default=None,
                   help="Cap on title n-gram features (fewer = faster)")
    t.add_argument("--quick", action="store_true",
                   help="Fast test run: 3000 titles, 100 trees, 5000 n-grams (unless set explicitly)")

    lb = sub.add_parser("label", help="Label rows with the rules and write a file to review")
    add_common(lb)
    lb.add_argument("--output", required=True)
    lb.add_argument("--sample", type=int, default=0,
                    help="Write a stratified sample of N unique titles for hand review")
    lb.add_argument("--logic-module", default="persona_rules")

    te = sub.add_parser("test", help="Evaluate a saved model on a human-reviewed golden file")
    add_common(te, need_input=False)
    te.add_argument("--model", default="persona_model.joblib")
    te.add_argument("--golden", required=True)
    te.add_argument("--errors-out", default=None)
    te.add_argument("--logic-module", default="persona_rules")

    pr = sub.add_parser("predict")
    add_common(pr)
    pr.add_argument("--model", default="persona_model.joblib")
    pr.add_argument("--output", required=True)
    pr.add_argument("--keep-probs", action="store_true")
    pr.add_argument("--sample", type=int, default=0,
                    help="Score only a random sample of N rows (for a quick look)")
    pr.add_argument("--all-personas", action="store_true",
                    help="Also write every persona the contact qualifies for, not only the top one")

    args = ap.parse_args()
    cols = SimpleNamespace(
        title=args.title_col, level=args.level_col, account=args.account_type_col,
        region=args.region_col, local=args.local_title_col,
    )
    {"label": cmd_label, "train": cmd_train, "test": cmd_test, "predict": cmd_predict}[args.command](args, cols)


if __name__ == "__main__":
    main()
