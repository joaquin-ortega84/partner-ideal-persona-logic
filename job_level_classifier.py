"""
Title-based Job Level classifier
================================
Relabels Job Level from the contact Title only. The original Job Level column is
not used for the decision; it is kept in "Job Level (Original)" for comparison.

Output tiers:
  Executive, Vice President, Senior Director, Director,
  Senior Manager, Manager, Individual Contributor, Analyst, Consultant, Unknown

How it works
  1. English seniority patterns are checked in order; the first match wins.
     Order matters: "Vice President & Chief Information Officer" is Executive,
     "Senior Director" is checked before "Director", and so on.
  2. Japanese titles fall back to the Japanese seniority terms (longest first).
  3. Titles with no seniority word get Unknown, so they can be reviewed.

Output columns added
  Job Level (Original)    the value as it was in the input
  Job Level (Classified)  the new label
  Job Level Source        title | japanese title | default (no seniority found, set to Unknown)
  Job Level Changed       True when the classified label differs from the original

Usage
  python job_level_classifier.py --input raw_data/data.csv --output relabeled.csv
  python job_level_classifier.py --input raw_data/data.csv --output relabeled.csv --title-col "Title"
"""

import argparse
import re
from types import SimpleNamespace

import pandas as pd

TIERS = [
    "Executive", "Vice President", "Senior Director", "Director",
    "Senior Manager", "Manager", "Individual Contributor",
]
UNKNOWN = "Unknown"
# Rows with no seniority word in the title, and no usable original level, go here.
DEFAULT_TIER = "Unknown"

# ---------------------------------------------------------------------------
# 1. English seniority rules: (tier, regex on lower-cased title, rule name)
#    ORDER MATTERS. First match wins. Edit here to change the policy.
# ---------------------------------------------------------------------------
RULES = [
    # Account CTO / CIO are individual contributor roles. Checked first so the C-suite rule does not catch them.
    ("Individual Contributor", r"\baccount (cto|cio)\b", "account cto/cio"),
    # Assistant / support roles for someone else. Checked early so "Assistant to the VP" does not match VP or Executive.
    ("Individual Contributor", r"\bassistant (to|of)\b|\basistente? (de|to)\b|\bass(istant)? to\b|\bea to\b|\bexecutive assistant\b",
     "assistant to/of variants"),
    ("Executive", r"\bceo\b|\bcto\b|\bcio\b|\bcoo\b|\bcfo\b|\bciso\b|\bcso\b|\bcco\b|\bcdo\b|\bcpo\b|\bcdto\b"
                  r"|\bchief (\w+ )*officer\b|\bchief executive\b|\bchief information\b|\bchief technology\b"
                  r"|\bdsi\b|\brsi\b|\bgeschäftsführer\b|\bgeschaftsfuhrer\b"
                  r"|(?<!vice )\bpresident\b|\bfounder\b|\bmanaging partner\b|\bmanaging director\b", "c-suite/president"),
    # All VP variants (VP, SVP, EVP, AVP, assistant vice president) are consolidated into Vice President
    ("Vice President", r"\bvice president\b|\bassistant vice president\b|\bsvp\b|\bevp\b|\bavp\b|\bvp\b", "vice president"),
    ("Senior Director", r"\bsenior director\b|\bsr\.? director\b|\bsnr\.? director\b|\bsenior dir\b", "senior director"),
    ("Senior Manager", r"\bsenior manager\b|\bsr\.? manager\b|\bsnr\.? manager\b"
                       r"|\bsenior mgr\b|\bsr\.? mgr\b", "senior manager"),
    # "Head of" is mapped to Vice President (policy). Checked before the generic Director rule.
    ("Vice President", r"\bhead\b", "head"),
    ("Director", r"\bdirector\b|\bdirectrice\b|\bgeneral manager\b|\bgm\b|\bleiter\b|\bresponsable\b", "director"),
    # Assistant Manager is below Manager, treated as Individual Contributor (matches the persona exclusion list)
    ("Individual Contributor", r"\bassistant manager\b", "assistant manager"),
    # Program / project / delivery managers and product / service owners are individual contributor roles
    ("Individual Contributor", r"\bprogram manager\b|\bproject manager\b|\bdelivery manager\b|\bproduct owner\b|\bservice owner\b|\bprocurement manager\b|\bdelivery lead(er)?\b",
     "program/project/delivery/procurement manager, delivery lead/leader, owners"),
    ("Manager", r"\bmanager\b|\bmgr\b|\bgerente\b|\bsection chief\b|\blead\b|\bteam leader\b|\bpm\b", "manager"),
    # Analyst and Consultant are their own job levels, not Individual Contributor
    ("Analyst", r"\banalyst\b", "analyst"),
    ("Consultant", r"\bconsultant\b", "consultant"),
    ("Individual Contributor", r"\bengineer\b|\bspecialist\b|\bcoordinator\b|\btechnician\b"
                    r"|\badministrator\b|\badmin\b|\bagent\b|\bintern\b|\bassistant\b|\bdeveloper\b"
                    r"|\barchitect\b", "individual contributor"),
]

# ---------------------------------------------------------------------------
# 2. Japanese seniority terms (copied from persona_rules.py JAPANESE_TITLE_TIERS)
# ---------------------------------------------------------------------------
JAPANESE_TITLE_TIERS = {
    "執行役員": "Executive",
    "本部長": "Senior Director",
    "統括部長": "Senior Director",
    "部長": "Director",
    "担当部長": "Director",
    "室長": "Director",
    "ジェネラルマネージャー": "Director",
    "副部長": "Senior Manager",
    "次長": "Senior Manager",
    "グループマネージャー": "Manager",
    "グループ長": "Manager",
    "シニアマネージャー": "Senior Manager",
    "課長": "Manager",
    "マネージャー": "Manager",
}

# ---------------------------------------------------------------------------
# 3. Original Job Level aliases (copied from persona_rules.py LEVEL_ALIASES)
# ---------------------------------------------------------------------------
LEVEL_ALIASES = {
    "executive": "Executive",
    "vice president": "Vice President",
    "vp": "Vice President",
    "senior director": "Senior Director",
    "sr director": "Senior Director",
    "sr. director": "Senior Director",
    "director": "Director",
    "senior manager": "Senior Manager",
    "sr manager": "Senior Manager",
    "sr. manager": "Senior Manager",
    "manager": "Manager",
    "entry level": "Individual Contributor",
    "individual contributor": "Individual Contributor",
    "ic": "Individual Contributor",
}


def is_blank(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == ""


def normalize_original(raw) -> str:
    """Original Job Level mapped to one of the 7 tiers, or Unknown."""
    if is_blank(raw):
        return UNKNOWN
    s = str(raw).strip().lower()
    if s in ("nan", "none", "(blank)"):
        return UNKNOWN
    return LEVEL_ALIASES.get(s, UNKNOWN)


def classify_title(title):
    """Returns (tier, source) from the title alone. tier is None when no seniority word is found."""
    if is_blank(title):
        return None, None
    t = str(title)
    low = t.lower()
    for tier, pattern, _name in RULES:
        if re.search(pattern, low):
            return tier, "title"
    if re.search(r"[぀-ヿ一-鿿]", t):
        for term in sorted(JAPANESE_TITLE_TIERS, key=len, reverse=True):
            if term in t:
                return JAPANESE_TITLE_TIERS[term], "japanese title"
    return None, None


def read_table(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp932", low_memory=False)


def classify_frame(df: pd.DataFrame, title_col: str, level_col: str) -> pd.DataFrame:
    df = df.copy()
    original = df[level_col] if level_col in df.columns else pd.Series([None] * len(df), index=df.index)
    titles = df[title_col] if title_col in df.columns else pd.Series([None] * len(df), index=df.index)

    labels, sources = [], []
    for title, raw in zip(titles, original):
        tier, source = classify_title(title)
        if tier is None:
            tier, source = DEFAULT_TIER, "default (no seniority found)"
        labels.append(tier)
        sources.append(source)

    df["Job Level (Original)"] = original
    df["Job Level (Classified)"] = labels
    df["Job Level Source"] = sources
    df["Job Level Changed"] = [
        lab != normalize_original(raw) for lab, raw in zip(labels, original)
    ]
    return df


def main():
    ap = argparse.ArgumentParser(description="Relabel Job Level from the contact title.")
    ap.add_argument("--input", required=True, help="CSV or Excel file with Title and Job Level columns")
    ap.add_argument("--output", required=True, help="Output CSV path")
    ap.add_argument("--title-col", default="Title")
    ap.add_argument("--level-col", default="Job Level")
    args = ap.parse_args()

    df = read_table(args.input)
    if args.title_col not in df.columns:
        raise SystemExit(f"Title column '{args.title_col}' not found. Columns: {list(df.columns)[:20]}")

    out = classify_frame(df, args.title_col, args.level_col)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")

    total = len(out)
    print(f"Rows: {total:,}")
    print("\nSource:")
    print(out["Job Level Source"].fillna("unknown").value_counts().to_string())
    print("\nClassified Job Level:")
    print(out["Job Level (Classified)"].value_counts().to_string())
    changed = int(out["Job Level Changed"].sum())
    print(f"\nChanged from original: {changed:,} ({changed / total:.1%})")
    print(f"Output written to: {args.output}")


if __name__ == "__main__":
    main()
