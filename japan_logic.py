"""
Japan Ideal Persona Tagger
==========================

Runs the Ideal Persona logic for Japan only. Rows where Activity Region L2 is
"Japan" (case-insensitive) are kept. All other rows are dropped.

Shared English keyword lists, exclusions and Job Level rules come from
logic_new.py, which must be in the same folder as this script.

For each Japan row, rules are applied in this order:

  1. Exclusions   English exclusion terms, then 係長 / 主任.
  2. Seniority    Job Level. If it is blank or unrecognized, the tier is taken
                  from the Japanese title (see JAPANESE_TITLE_TIERS).
  3. English      Persona keywords from logic_new, in PERSONA_PRIORITY order,
                  checked against the seniority tier.
  4. Japanese     Japanese keywords (substring match), only if step 3 found
                  nothing and the title contains Japanese characters.

Output columns added:
  Persona Type             persona name, or blank
  Partner Ideal Persona    True / False
  Match Source             English keyword | Japanese keyword | excluded | blank
  Level Source             Job Level | Title | none

Usage:
    python logic_japan.py input.xlsx output.csv
    python logic_japan.py input.csv output.csv --title-col "CM Title" \
        --level-col "LeadorContact.Job_Level" --region-col "Activity Region L2"
"""

import argparse
import re
import sys

import pandas as pd

import logic_new as shared  # shared English keywords, exclusions and level rules

JAPAN_REGION = "japan"

# ---------------------------------------------------------------------------
# Japan-only configuration
# ---------------------------------------------------------------------------

# Japanese title keywords (Christine Wu, 14 Sep 2026). Highest and High only.
# Medium terms (DX推進, デジタル推進, デジタル戦略, 働き方改革, ワークスタイル,
# 従業員体験) never qualify on their own, so they are not listed here.
JAPANESE_PERSONA_KEYWORDS = {
    "IT Leadership": [
        "情報システム",          # Information Systems
        "情シス",                # Corporate IT (short for 情報システム)
        "IT企画",                # IT Planning
        "IT戦略",                # IT Strategy
        "IT基盤",                # IT Infrastructure / IT Platform
        "ITインフラ",            # IT Infrastructure
        "システム企画",          # Systems Planning
        "システム基盤",          # Systems Infrastructure / IT Platform
        "社内情報システム",      # Corporate Information Systems
        "社内IT",                # Internal IT / Corporate IT
        "社内システム",          # Internal Systems / Corporate Systems
    ],
    "DEX Leadership": [
        "デジタルワークプレイス",        # Digital Workplace
        "デジタルワークスペース",        # Digital Workspace
        "エンドポイント",                # Endpoint
        "PC管理",                        # PC Management / Endpoint Management
        "PC運用",                        # PC Operations / Endpoint Operations
        "クライアント管理",              # Client Device Management / Endpoint Management
        "ヘルプデスク",                  # Help Desk
        "サービスデスク",                # Service Desk
        "ユーザーサポート",              # User Support / End-User Support
    ],
    "DEX Managers": [
        "デジタルワークプレイス",        # Digital Workplace
        "デジタルワークスペース",        # Digital Workspace
        "エンドポイント",                # Endpoint
        "PC管理",                        # PC Management / Endpoint Management
        "PC運用",                        # PC Operations / Endpoint Operations
        "クライアント管理",              # Client Device Management / Endpoint Management
        "ヘルプデスク",                  # Help Desk
        "サービスデスク",                # Service Desk
        "ユーザーサポート",              # User Support / End-User Support
    ],
    "Senior Service Delivery": [
        "ITサービスマネジメント",  # IT Service Management
        "ITサービス",              # IT Services
        "IT運用",                  # IT Operations
        "システム運用",            # Systems Operations
        "運用管理",                # Operations Management
        "運用保守",                # Operations & Maintenance
        "ITサポート",              # IT Support
    ],
}

# Titles excluded outright: 係長 = Assistant Manager / Section Chief,
# 主任 = Senior Staff / Supervisor.
JAPANESE_EXCLUSION_KEYWORDS = ["係長", "主任"]

# Seniority fallback when Job Level is blank or unrecognized.
# Longest terms are matched first, so 副部長 is not read as 部長.
JAPANESE_TITLE_TIERS = {
    "執行役員": "Executive",
    "本部長": "Senior Director",
    "統括部長": "Senior Director",
    "部長": "Director",
    "担当部長": "Director",
    "室長": "Director",
    "ジェネラルマネージャー": "Director",
    "副部長": "Senior Manager",   # DECISION: confirm
    "次長": "Senior Manager",     # DECISION: confirm
    "グループマネージャー": "Senior Manager",
    "グループ長": "Senior Manager",
    "シニアマネージャー": "Senior Manager",
    "課長": "Manager",
    "マネージャー": "Manager",
}

_JAPANESE_CHARS = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


def is_japan_row(region) -> bool:
    if _is_missing(region):
        return False
    return str(region).strip().lower() == JAPAN_REGION


def has_japanese(title) -> bool:
    if _is_missing(title):
        return False
    return _JAPANESE_CHARS.search(str(title)) is not None


def japanese_excluded(title) -> bool:
    if _is_missing(title):
        return False
    return any(kw in str(title) for kw in JAPANESE_EXCLUSION_KEYWORDS)


def japanese_matches(title, persona: str) -> bool:
    if _is_missing(title):
        return False
    return any(kw in str(title) for kw in JAPANESE_PERSONA_KEYWORDS.get(persona, []))


def japanese_title_level(title) -> str:
    if _is_missing(title):
        return "Unknown"
    text = str(title)
    for term in sorted(JAPANESE_TITLE_TIERS, key=len, reverse=True):
        if term in text:
            return JAPANESE_TITLE_TIERS[term]
    return "Unknown"


# ---------------------------------------------------------------------------
# Japan tagging
# ---------------------------------------------------------------------------

def tag_japan_contact(title, raw_job_level):
    """Returns (persona, is_ideal_persona, match_source, level_source)."""
    if shared.title_excluded(title) or japanese_excluded(title):
        return "", False, "excluded", ""

    # Seniority: Job Level first, Japanese title only as fallback.
    level = shared.normalize_job_level(raw_job_level)
    level_source = "Job Level"
    if level == "Unknown":
        level = japanese_title_level(title)
        level_source = "Title" if level != "Unknown" else "none"

    # Step 3: English keywords.
    for persona in shared.PERSONA_PRIORITY:
        if not shared.title_matches(title, persona):
            continue
        if level not in shared.PERSONA_JOB_LEVELS[persona]:
            continue
        required = shared.EXTRA_TITLE_REQUIREMENT.get((persona, level))
        if required and not any(shared.title_contains_word(title, w) for w in required):
            continue
        return persona, True, "English keyword", level_source

    # Step 4: Japanese keywords, only for titles with Japanese characters.
    if has_japanese(title):
        for persona in shared.PERSONA_PRIORITY:
            if persona not in JAPANESE_PERSONA_KEYWORDS:
                continue
            if not japanese_matches(title, persona):
                continue
            if level not in shared.PERSONA_JOB_LEVELS[persona]:
                continue
            return persona, True, "Japanese keyword", level_source

    return "", False, "", level_source


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------

def process_japan(input_path, output_path, title_col, level_col, region_col):
    if input_path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(input_path)
    else:
        df = pd.read_csv(input_path)

    for col in (title_col, level_col, region_col):
        if col not in df.columns:
            sys.exit(f"Column not found in input: {col!r}")

    total_rows = len(df)
    df = df[df[region_col].apply(is_japan_row)].copy()

    results = [tag_japan_contact(t, l) for t, l in zip(df[title_col], df[level_col])]
    df["Persona Type"] = [r[0] for r in results]
    df["Partner Ideal Persona"] = [r[1] for r in results]
    df["Match Source"] = [r[2] for r in results]
    df["Level Source"] = [r[3] for r in results]

    if not output_path.lower().endswith(".csv"):
        output_path = output_path.rsplit(".", 1)[0] + ".csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    tagged = int(df["Partner Ideal Persona"].sum())
    print(f"Input rows: {total_rows}")
    print(f"Japan rows: {len(df)}")
    print(f"Tagged as Partner Ideal Persona: {tagged}")
    print("\nBy persona:")
    print(df["Persona Type"].replace("", "None").value_counts().to_string())
    print("\nBy match source:")
    print(df["Match Source"].replace("", "not tagged").value_counts().to_string())
    print(f"\nOutput written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Tag Japan contacts with the Ideal Persona model.")
    parser.add_argument("input_file", help="Path to input .xlsx or .csv")
    parser.add_argument("output_file", help="Path to write Japan output (always CSV)")
    parser.add_argument("--title-col", default="CM Title")
    parser.add_argument("--level-col", default="LeadorContact.Job_Level")
    parser.add_argument("--region-col", default="Activity Region L2")
    args = parser.parse_args()

    process_japan(args.input_file, args.output_file,
                  args.title_col, args.level_col, args.region_col)


if __name__ == "__main__":
    main()
