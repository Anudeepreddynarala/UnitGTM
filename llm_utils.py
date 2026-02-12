"""
LLM Integration Module for GTM Account Prioritization
Handles column mapping and segment classification using OpenAI API
"""
import os
import json
from typing import Dict, List, Optional
from openai import OpenAI

# Initialize OpenAI client
client = None

# Default model - gpt-4o-mini is cost-effective and capable
DEFAULT_MODEL = "gpt-4o-mini"


def get_client() -> OpenAI:
    """Get or create OpenAI client"""
    global client
    if client is None:
        # Try environment variable first
        api_key = os.environ.get("OPENAI_API_KEY")

        # Try Streamlit secrets if env var not set
        if not api_key:
            try:
                import streamlit as st
                api_key = st.secrets.get("OPENAI_API_KEY")
            except Exception:
                pass

        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment or Streamlit secrets")
        client = OpenAI(api_key=api_key)
    return client


# Standard fields that we expect in the data
STANDARD_FIELDS = [
    'company_name',
    'segment',
    'subsegment',
    'revenue',
    'end_customer_type',
    'money_flow_today',
    'total_funding',
    'funding_stage',
    'num_employees',
    'opportunities_count',
    'last_activity_date'
]

# Cache for segment classifications to avoid repeated LLM calls
_segment_cache: Dict[tuple, Dict] = {}


def map_columns_with_llm(headers: List[str]) -> Dict[str, Optional[str]]:
    """
    Use LLM to map spreadsheet column headers to standard field names.

    Args:
        headers: List of column headers from the uploaded file

    Returns:
        Dict mapping standard field names to original column names (or None if not found)
    """
    prompt = f"""You are helping map spreadsheet column headers to standard field names for a GTM (Go-To-Market) account prioritization system.

Given these column headers from an uploaded file:
{json.dumps(headers, indent=2)}

Map them to these standard fields (return null if no matching column exists):
- company_name: The company/account name
- segment: The business segment/category (e.g., "Financial Services", "Marketplaces", "SaaS")
- subsegment: The sub-segment or more specific category
- revenue: Annual revenue or ARR
- end_customer_type: B2B, B2C, or Both
- money_flow_today: Whether they process money/payments on platform (boolean)
- total_funding: Total funding raised
- funding_stage: Funding stage (Seed, Series A, B, C, etc.)
- num_employees: Number of employees
- opportunities_count: Number of sales opportunities
- last_activity_date: Date of last activity/engagement

Return a JSON object where keys are the standard field names and values are the matching column headers from the input (exact match to the header string), or null if no match found.

Example response:
{{"company_name": "Company Name", "segment": "Account.Segment_C", "revenue": "Revenue", "end_customer_type": null}}

Return ONLY the JSON object, no other text."""

    try:
        response = get_client().chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0
        )

        result_text = response.choices[0].message.content.strip()
        # Handle potential markdown code blocks
        if result_text.startswith("```"):
            result_text = result_text.split("```")[1]
            if result_text.startswith("json"):
                result_text = result_text[4:]
            result_text = result_text.strip()

        mapping = json.loads(result_text)
        return mapping

    except Exception as e:
        print(f"LLM column mapping error: {e}")
        return {field: None for field in STANDARD_FIELDS}


def classify_segment_with_llm(segment: str, subsegment: str) -> Dict:
    """
    Use LLM to classify a segment/subsegment into payments categories.

    Args:
        segment: The segment name
        subsegment: The subsegment name

    Returns:
        Dict with 'segment_bucket' (payments_native/payments_adjacent/other) and 'segment_points' (0-2)
    """
    cache_key = (segment, subsegment)

    # Check cache first
    if cache_key in _segment_cache:
        return _segment_cache[cache_key]

    # Handle empty/null values
    if not segment or segment == '-' or str(segment).lower() == 'nan':
        result = {"segment_bucket": "other", "segment_points": 0}
        _segment_cache[cache_key] = result
        return result

    prompt = f"""You are classifying business segments for a payments infrastructure company (similar to Stripe, Unit, etc.).

Classify this business segment into one of three categories based on how central payments are to their business model:

Segment: {segment}
Sub-segment: {subsegment if subsegment and str(subsegment).lower() != 'nan' else 'N/A'}

Categories:
1. "payments_native" (2 points): Payments are CORE to the business model
   - Examples: Payment processors, financial services, lending platforms, neobanks, payroll companies, invoicing/billing platforms, money transfer services, business banking
   - These companies MUST process payments to function

2. "payments_adjacent" (1 point): Payments are important but not the core product
   - Examples: Marketplaces, e-commerce platforms, SaaS with billing, on-demand labor platforms, subscription businesses
   - These companies benefit significantly from integrated payments

3. "other" (0 points): Payments are incidental or not relevant
   - Examples: Media companies, analytics tools, collaboration software, content platforms
   - Payments are just for collecting their own fees, not central to value prop

Return ONLY a JSON object with two fields:
- "segment_bucket": one of "payments_native", "payments_adjacent", or "other"
- "segment_points": 2, 1, or 0 respectively

Example: {{"segment_bucket": "payments_native", "segment_points": 2}}"""

    try:
        response = get_client().chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0
        )

        result_text = response.choices[0].message.content.strip()
        # Handle potential markdown code blocks
        if result_text.startswith("```"):
            result_text = result_text.split("```")[1]
            if result_text.startswith("json"):
                result_text = result_text[4:]
            result_text = result_text.strip()

        result = json.loads(result_text)

        # Validate response
        if result.get("segment_bucket") not in ["payments_native", "payments_adjacent", "other"]:
            result = {"segment_bucket": "other", "segment_points": 0}

        _segment_cache[cache_key] = result
        return result

    except Exception as e:
        print(f"LLM segment classification error: {e}")
        result = {"segment_bucket": "other", "segment_points": 0}
        _segment_cache[cache_key] = result
        return result


def batch_classify_segments(segments: List[tuple], progress_callback=None) -> Dict[tuple, Dict]:
    """
    Classify multiple unique segment/subsegment pairs.
    Uses caching to avoid redundant LLM calls.

    Args:
        segments: List of (segment, subsegment) tuples
        progress_callback: Optional callback(current, total) for progress updates

    Returns:
        Dict mapping (segment, subsegment) tuples to classification results
    """
    results = {}
    total = len(segments)
    for i, (segment, subsegment) in enumerate(segments):
        if progress_callback:
            progress_callback(i + 1, total)
        results[(segment, subsegment)] = classify_segment_with_llm(segment, subsegment)
    return results


def clear_segment_cache():
    """Clear the segment classification cache"""
    global _segment_cache
    _segment_cache = {}
