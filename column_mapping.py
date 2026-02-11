"""
Column Mapping Module for GTM Account Prioritization
Handles automatic column mapping with fuzzy matching and LLM fallback
"""
import pandas as pd
from typing import Dict, List, Optional
from difflib import SequenceMatcher

# Standard fields we want to map to
STANDARD_FIELDS = {
    'company_name': ['company name', 'company', 'account name', 'name', 'account', 'organization'],
    'segment': ['segment', 'account.segment_c', 'account segment', 'industry', 'vertical'],
    'subsegment': ['subsegment', 'sub-segment', 'sub segment', 'account.sub_segment_c', 'account sub segment'],
    'revenue': ['revenue', 'arr', 'annual revenue', 'total revenue', 'mrr'],
    'end_customer_type': ['end customer type', 'customer type', 'end_customer_type', 'b2b/b2c', 'customer segment'],
    'money_flow_today': ['money flow', 'money flow on-platform today', 'payments', 'money flow on platform', 'processes payments'],
    'total_funding': ['total funding', 'funding', 'funding total', 'raised', 'total raised'],
    'funding_stage': ['funding stage', 'stage', 'round', 'funding round', 'last round'],
    'num_employees': ['num employees', 'employees', 'employee count', 'headcount', 'num employees - organization', 'company size'],
    'opportunities_count': ['opportunities', 'opportunities count', 'opps', 'opportunity count', 'deals', 'pipeline'],
    'last_activity_date': ['last activity', 'last activity date', 'activity date', 'last contact', 'last engagement']
}

# Canonical column names for normalized dataframe
CANONICAL_NAMES = {
    'company_name': 'Company Name',
    'segment': 'Segment',
    'subsegment': 'Subsegment',
    'revenue': 'Revenue',
    'end_customer_type': 'End Customer Type',
    'money_flow_today': 'Money Flow Today',
    'total_funding': 'Total Funding',
    'funding_stage': 'Funding Stage',
    'num_employees': 'Num Employees',
    'opportunities_count': 'Opportunities Count',
    'last_activity_date': 'Last Activity Date'
}


def normalize_header(header: str) -> str:
    """Normalize a header string for comparison"""
    return header.lower().strip().replace('_', ' ').replace('-', ' ').replace('.', ' ')


def similarity_score(s1: str, s2: str) -> float:
    """Calculate similarity between two strings"""
    return SequenceMatcher(None, normalize_header(s1), normalize_header(s2)).ratio()


def fuzzy_match_columns(headers: List[str]) -> Dict[str, Optional[str]]:
    """
    Match column headers to standard fields using fuzzy matching.

    Args:
        headers: List of column headers from the uploaded file

    Returns:
        Dict mapping standard field names to original column names (or None if not found)
    """
    mapping = {}
    used_headers = set()

    for field, variants in STANDARD_FIELDS.items():
        best_match = None
        best_score = 0

        for header in headers:
            if header in used_headers:
                continue

            normalized = normalize_header(header)

            # Check for exact match with variants
            for variant in variants:
                if normalized == variant:
                    best_match = header
                    best_score = 1.0
                    break

            # If no exact match, try fuzzy matching
            if best_score < 1.0:
                for variant in variants:
                    score = similarity_score(header, variant)
                    if score > best_score and score >= 0.7:  # Threshold for fuzzy match
                        best_match = header
                        best_score = score

        if best_match:
            mapping[field] = best_match
            used_headers.add(best_match)
        else:
            mapping[field] = None

    return mapping


def get_column_mapping(headers: List[str], use_llm: bool = True) -> Dict[str, Optional[str]]:
    """
    Get column mapping using fuzzy matching first, then LLM fallback for unmapped fields.

    Args:
        headers: List of column headers from the uploaded file
        use_llm: Whether to use LLM for unmapped fields

    Returns:
        Dict mapping standard field names to original column names
    """
    # First try fuzzy matching
    mapping = fuzzy_match_columns(headers)

    # Check if we have unmapped required fields
    unmapped_fields = [field for field, col in mapping.items() if col is None]

    # If there are unmapped fields and LLM is enabled, try LLM
    if unmapped_fields and use_llm:
        try:
            from llm_utils import map_columns_with_llm
            llm_mapping = map_columns_with_llm(headers)

            # Fill in unmapped fields from LLM results
            for field in unmapped_fields:
                if llm_mapping.get(field):
                    # Verify the LLM suggestion is a valid header
                    if llm_mapping[field] in headers:
                        mapping[field] = llm_mapping[field]

        except Exception as e:
            print(f"LLM column mapping failed: {e}")

    return mapping


def normalize_dataframe(df: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> pd.DataFrame:
    """
    Normalize a DataFrame using the column mapping.
    Creates a new DataFrame with canonical column names.

    Args:
        df: Original DataFrame with uploaded data
        mapping: Dict mapping standard field names to original column names

    Returns:
        Normalized DataFrame with canonical column names
    """
    normalized_data = {}

    for field, original_col in mapping.items():
        canonical_name = CANONICAL_NAMES.get(field, field)

        if original_col and original_col in df.columns:
            normalized_data[canonical_name] = df[original_col].copy()
        else:
            # Create empty column with appropriate dtype
            if field in ['revenue', 'total_funding', 'num_employees', 'opportunities_count']:
                normalized_data[canonical_name] = pd.Series([None] * len(df), dtype='float64')
            elif field == 'money_flow_today':
                normalized_data[canonical_name] = pd.Series([False] * len(df), dtype='bool')
            elif field == 'last_activity_date':
                normalized_data[canonical_name] = pd.Series([None] * len(df), dtype='datetime64[ns]')
            else:
                normalized_data[canonical_name] = pd.Series([None] * len(df), dtype='object')

    result_df = pd.DataFrame(normalized_data)

    # Clean up data types
    result_df = _clean_data_types(result_df)

    return result_df


def _clean_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and convert data types in the normalized DataFrame"""

    # Numeric columns
    numeric_cols = ['Revenue', 'Total Funding', 'Num Employees', 'Opportunities Count']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Boolean column
    if 'Money Flow Today' in df.columns:
        df['Money Flow Today'] = df['Money Flow Today'].apply(_to_bool)

    # Date column
    if 'Last Activity Date' in df.columns:
        df['Last Activity Date'] = pd.to_datetime(df['Last Activity Date'], errors='coerce')

    # String columns - clean up
    string_cols = ['Company Name', 'Segment', 'Subsegment', 'End Customer Type', 'Funding Stage']
    for col in string_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).replace('nan', '').replace('None', '')

    return df


def _to_bool(value) -> bool:
    """Convert various values to boolean"""
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in ['true', 'yes', '1', 'y']
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def get_mapping_preview(headers: List[str], mapping: Dict[str, Optional[str]]) -> List[Dict]:
    """
    Generate a preview of the column mapping for user confirmation.

    Args:
        headers: Original column headers
        mapping: The computed mapping

    Returns:
        List of dicts with field info for display
    """
    preview = []
    for field, original_col in mapping.items():
        preview.append({
            'Standard Field': CANONICAL_NAMES.get(field, field),
            'Mapped Column': original_col or '(not found)',
            'Status': 'Mapped' if original_col else 'Missing'
        })
    return preview
