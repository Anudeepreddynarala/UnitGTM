"""
Scoring Framework for Unit GTM Account Prioritization
Updated with new scoring rules and warmth calculation
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional

# Late funding stages that qualify for funding points
LATE_FUNDING_STAGES = {
    'series_f', 'series f', 'series_e', 'series e', 'series_d', 'series d',
    'series_c', 'series c', 'growth equity vc', 'buyout', 'exited', 'ipo',
    'late stage', 'late_stage', 'growth'
}

# Hardcoded segment classification fallback (used when LLM is disabled)
SEGMENT_FALLBACK = {
    'financial services (fs)': {'segment_bucket': 'payments_native', 'segment_points': 2},
    'marketplaces (mp)': {'segment_bucket': 'payments_adjacent', 'segment_points': 1},
    'horizontal saas (hs)': {'segment_bucket': 'payments_adjacent', 'segment_points': 1},
    'vertical saas (vs)': {'segment_bucket': 'payments_adjacent', 'segment_points': 1},
    'business services (bs)': {'segment_bucket': 'other', 'segment_points': 0},
}


def score_revenue(revenue) -> int:
    """
    Score revenue (0-4 points)
    - >= $5B: 4 pts
    - >= $100M: 2 pts
    - >= $10M: 1 pt
    - < $10M or unknown: 0 pts
    """
    if pd.isna(revenue) or revenue == 0:
        return 0
    if revenue >= 5_000_000_000:
        return 4
    elif revenue >= 100_000_000:
        return 2
    elif revenue >= 10_000_000:
        return 1
    return 0


def score_end_customer(customer_type) -> int:
    """
    Score end customer type (0-3 points)
    - B2B: 3 pts
    - Both: 2 pts
    - B2C: 0 pts
    """
    if pd.isna(customer_type) or str(customer_type).strip() == '':
        return 1  # Unknown defaults to middle
    customer_type_str = str(customer_type).upper().strip()
    if customer_type_str == 'B2B':
        return 3
    elif customer_type_str == 'BOTH':
        return 2
    elif customer_type_str == 'B2C':
        return 0
    return 1


def score_money_flow(money_flow) -> int:
    """
    Score money flow on-platform (0-2 points)
    - True: 2 pts
    - False: 0 pts
    """
    if money_flow is True or str(money_flow).lower() == 'true':
        return 2
    return 0


def score_segment_llm(segment: str, subsegment: str, segment_cache: Dict, use_llm: bool = True) -> int:
    """
    Score segment using LLM classification (0-2 points)
    - payments_native: 2 pts
    - payments_adjacent: 1 pt
    - other: 0 pts

    Uses cached results to avoid repeated LLM calls.
    Falls back to hardcoded mapping when LLM is disabled.
    """
    cache_key = (str(segment), str(subsegment))

    # Check cache first
    if cache_key in segment_cache:
        return segment_cache[cache_key].get('segment_points', 0)

    # If LLM is disabled, use hardcoded fallback
    if not use_llm:
        segment_lower = str(segment).lower().strip()
        if segment_lower in SEGMENT_FALLBACK:
            return SEGMENT_FALLBACK[segment_lower].get('segment_points', 0)
        return 0

    # Use LLM for classification
    try:
        from llm_utils import classify_segment_with_llm
        result = classify_segment_with_llm(segment, subsegment)
        segment_cache[cache_key] = result
        return result.get('segment_points', 0)
    except Exception as e:
        # Fall back to hardcoded if LLM fails
        segment_lower = str(segment).lower().strip()
        if segment_lower in SEGMENT_FALLBACK:
            return SEGMENT_FALLBACK[segment_lower].get('segment_points', 0)
        return 0


def score_funding(total_funding, funding_stage) -> int:
    """
    Score funding (0-1 point)
    - >= $200M total funding OR late stage: 1 pt
    - Otherwise: 0 pts
    """
    # Check total funding threshold
    if not pd.isna(total_funding) and total_funding >= 200_000_000:
        return 1

    # Check funding stage
    if not pd.isna(funding_stage):
        stage_lower = str(funding_stage).lower().strip()
        if stage_lower in LATE_FUNDING_STAGES:
            return 1

    return 0


def score_size(num_employees) -> int:
    """
    Score company size (0-1 point)
    - >= 200 employees: 1 pt
    - < 200 employees: 0 pts
    """
    if pd.isna(num_employees):
        return 0
    if num_employees >= 200:
        return 1
    return 0


def calculate_warmth(opportunities_count, last_activity_date) -> str:
    """
    Calculate warmth based on opportunities and activity (Hot/Warm/Cold)

    - Hot: 2+ opportunities AND last activity within the last 12 months
    - Warm: Exactly 1 opportunity with last activity within the last 12 months
    - Cold: Everything else
    """
    now = datetime.now()
    twelve_months_ago = now - timedelta(days=365)

    # Parse last activity date
    activity_date = None
    if not pd.isna(last_activity_date):
        try:
            if isinstance(last_activity_date, str):
                activity_date = pd.to_datetime(last_activity_date)
            else:
                activity_date = last_activity_date
        except Exception:
            pass

    # Check if activity is within last 12 months
    activity_in_12_months = activity_date is not None and activity_date >= twelve_months_ago

    # Get opportunities count (default to 0 if missing)
    opps = 0
    if not pd.isna(opportunities_count):
        opps = int(opportunities_count)

    # Hot: 2+ opportunities AND last activity within the last 12 months
    if opps >= 2 and activity_in_12_months:
        return 'Hot'

    # Warm: Exactly 1 opportunity with last activity within the last 12 months
    if opps == 1 and activity_in_12_months:
        return 'Warm'

    # Cold: everything else
    return 'Cold'


def assign_tier(fit_score: float) -> int:
    """
    Assign tier based on total fit score
    - Tier 1: >= 9 (high priority)
    - Tier 2: 6-8 (medium)
    - Tier 3: <= 5 (low)
    """
    if fit_score >= 9:
        return 1
    elif fit_score >= 6:
        return 2
    return 3


def calculate_score(row: dict, segment_cache: Dict, use_llm: bool = True) -> dict:
    """
    Calculate total score for an account (0-13 points max)

    Components:
    - Revenue: 0-4 pts
    - Customer Type: 0-3 pts
    - Money Flow: 0-2 pts
    - Segment: 0-2 pts (LLM)
    - Funding: 0-1 pt
    - Size: 0-1 pt
    """
    revenue_pts = score_revenue(row.get('Revenue'))
    customer_pts = score_end_customer(row.get('End Customer Type'))
    money_flow_pts = score_money_flow(row.get('Money Flow Today'))
    segment_pts = score_segment_llm(
        row.get('Segment', ''),
        row.get('Subsegment', ''),
        segment_cache,
        use_llm=use_llm
    )
    funding_pts = score_funding(
        row.get('Total Funding'),
        row.get('Funding Stage')
    )
    size_pts = score_size(row.get('Num Employees'))

    total = revenue_pts + customer_pts + money_flow_pts + segment_pts + funding_pts + size_pts

    warmth = calculate_warmth(
        row.get('Opportunities Count'),
        row.get('Last Activity Date')
    )

    return {
        'revenue_pts': revenue_pts,
        'customer_pts': customer_pts,
        'money_flow_pts': money_flow_pts,
        'segment_pts': segment_pts,
        'funding_pts': funding_pts,
        'size_pts': size_pts,
        'Fit_Score': total,
        'Warmth': warmth,
    }


def score_accounts(df: pd.DataFrame, use_llm: bool = True) -> pd.DataFrame:
    """
    Score all accounts in a DataFrame.

    Args:
        df: DataFrame with normalized column names
        use_llm: Whether to use LLM for segment classification

    Returns:
        DataFrame with scores, tier, and warmth added
    """
    # Build segment cache by classifying unique segment/subsegment pairs
    segment_cache = {}

    if use_llm:
        try:
            from llm_utils import batch_classify_segments

            # Get unique segment/subsegment combinations
            if 'Segment' in df.columns and 'Subsegment' in df.columns:
                unique_segments = df[['Segment', 'Subsegment']].drop_duplicates()
                segment_pairs = [(str(row['Segment']), str(row['Subsegment']))
                                 for _, row in unique_segments.iterrows()]
                segment_cache = batch_classify_segments(segment_pairs)
        except Exception as e:
            print(f"LLM batch classification failed: {e}")

    # Calculate scores for each row
    score_results = df.apply(
        lambda row: calculate_score(row.to_dict(), segment_cache, use_llm=use_llm),
        axis=1
    )
    score_df = pd.DataFrame(score_results.tolist())

    # Add tier
    score_df['Tier'] = score_df['Fit_Score'].apply(assign_tier)

    # Combine with original data
    result = pd.concat([df.reset_index(drop=True), score_df], axis=1)

    return result


def load_and_score_data(filepath: str, use_llm: bool = True) -> pd.DataFrame:
    """
    Load Excel data and apply scoring.
    This function handles the original file format with non-standard column names.

    Args:
        filepath: Path to the Excel file
        use_llm: Whether to use LLM for segment classification

    Returns:
        Scored DataFrame
    """
    df = pd.read_excel(filepath, sheet_name='Data')

    # Map original column names to canonical names
    column_mapping = {
        'Company Name': 'Company Name',
        'Account.Segment_C': 'Segment',
        'Account.Sub_Segment_C': 'Subsegment',
        'Revenue': 'Revenue',
        'End Customer Type': 'End Customer Type',
        'Money flow on-platform today': 'Money Flow Today',
        'Total Funding': 'Total Funding',
        'Funding Stage': 'Funding Stage',
        'Num Employees - Organization': 'Num Employees',
    }

    # Rename columns that exist
    rename_map = {k: v for k, v in column_mapping.items() if k in df.columns}
    df = df.rename(columns=rename_map)

    # Add missing columns with defaults
    if 'Opportunities Count' not in df.columns:
        df['Opportunities Count'] = 0
    if 'Last Activity Date' not in df.columns:
        df['Last Activity Date'] = None

    return score_accounts(df, use_llm=use_llm)


def load_and_score_uploaded_file(uploaded_file, use_llm: bool = True) -> pd.DataFrame:
    """
    Load and score data from an uploaded file (Excel or CSV).

    Args:
        uploaded_file: Streamlit uploaded file object
        use_llm: Whether to use LLM for column mapping and segment classification

    Returns:
        Scored DataFrame
    """
    from column_mapping import get_column_mapping, normalize_dataframe

    # Read file based on type
    filename = uploaded_file.name.lower()
    if filename.endswith('.xlsx') or filename.endswith('.xls'):
        # Try to read sheet named "Data" first, fall back to first sheet
        try:
            xl = pd.ExcelFile(uploaded_file)
            if 'Data' in xl.sheet_names:
                df = pd.read_excel(xl, sheet_name='Data')
            else:
                df = pd.read_excel(xl, sheet_name=0)
        except Exception:
            uploaded_file.seek(0)
            df = pd.read_excel(uploaded_file, sheet_name=0)
    elif filename.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    # Get column mapping
    headers = df.columns.tolist()
    mapping = get_column_mapping(headers, use_llm=use_llm)

    # Normalize dataframe
    normalized_df = normalize_dataframe(df, mapping)

    # Score accounts
    return score_accounts(normalized_df, use_llm=use_llm)
