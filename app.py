"""
Unit GTM Account Prioritization Dashboard
Supports file upload, LLM-assisted column mapping, and segment classification
"""
import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from scoring import load_and_score_uploaded_file
from column_mapping import get_column_mapping, get_mapping_preview

# Page config
st.set_page_config(
    page_title="Unit GTM Dashboard",
    page_icon="🎯",
    layout="wide"
)

# Styling
st.markdown("""
<style>
    div[data-testid="stMetricValue"] { font-size: 2.5rem; font-weight: 700; }
    div[data-testid="stMetricLabel"] { font-size: 1rem; }
    .top-10-header {
        background: linear-gradient(90deg, #1f77b4 0%, #2ca02c 100%);
        color: white;
        padding: 10px 15px;
        border-radius: 5px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Warmth sort order
WARMTH_ORDER = {'Hot': 0, 'Warm': 1, 'Cold': 2}


def add_revenue_bucket(df):
    """Add revenue bucket column for display"""
    def revenue_bucket(rev):
        if pd.isna(rev) or rev == 0:
            return "Unknown"
        if rev >= 5_000_000_000:
            return "Enterprise ($5B+)"
        elif rev >= 100_000_000:
            return "Large ($100M-$5B)"
        elif rev >= 10_000_000:
            return "Mid ($10M-$100M)"
        else:
            return "Small (<$10M)"

    df['Revenue Bucket'] = df['Revenue'].apply(revenue_bucket)
    return df


def format_currency(value):
    """Format currency values for display"""
    if pd.isna(value) or value == 0:
        return "-"
    if value >= 1_000_000_000:
        return f"${value/1_000_000_000:.1f}B"
    elif value >= 1_000_000:
        return f"${value/1_000_000:.1f}M"
    elif value >= 1_000:
        return f"${value/1_000:.0f}K"
    return f"${value:.0f}"


def sort_dataframe(df):
    """Sort dataframe by Tier (asc), Warmth (Hot>Warm>Cold), Fit_Score (desc)"""
    df = df.copy()
    df['_warmth_order'] = df['Warmth'].map(WARMTH_ORDER)
    df = df.sort_values(
        by=['Tier', '_warmth_order', 'Fit_Score'],
        ascending=[True, True, False]
    )
    df = df.drop(columns=['_warmth_order'])
    return df


def get_top_10_accounts(df):
    """Get top 10 accounts to reach out to (Tier 1 only, sorted by warmth and score)"""
    tier1 = df[df['Tier'] == 1].copy()
    if len(tier1) == 0:
        return pd.DataFrame()

    tier1['_warmth_order'] = tier1['Warmth'].map(WARMTH_ORDER)
    tier1 = tier1.sort_values(
        by=['_warmth_order', 'Fit_Score'],
        ascending=[True, False]
    )
    tier1 = tier1.drop(columns=['_warmth_order'])
    return tier1.head(10)


def main():
    st.title("Unit GTM Account Prioritization Dashboard")

    # === FILE UPLOAD SECTION ===
    st.sidebar.title("Upload Data")

    uploaded_file = st.sidebar.file_uploader(
        "Upload accounts file",
        type=['xlsx', 'xls', 'csv'],
        help="Upload an Excel or CSV file with account data. For Excel files, looks for a sheet named 'Data'."
    )

    df = None

    if uploaded_file is not None:
        try:
            # Read file first to get row count
            if uploaded_file.name.lower().endswith('.csv'):
                preview_df = pd.read_csv(uploaded_file)
            else:
                # Look for sheet named "Data", fall back to first sheet
                xl = pd.ExcelFile(uploaded_file)
                if 'Data' in xl.sheet_names:
                    preview_df = pd.read_excel(xl, sheet_name='Data')
                else:
                    preview_df = pd.read_excel(xl, sheet_name=0)

            row_count = len(preview_df)
            headers = preview_df.columns.tolist()

            # Show file info
            st.sidebar.info(f"Found {row_count} accounts")

            # Get mapping
            with st.expander("Column Mapping Preview", expanded=False):
                mapping = get_column_mapping(headers, use_llm=True)
                mapping_preview = get_mapping_preview(headers, mapping)
                st.dataframe(
                    pd.DataFrame(mapping_preview),
                    hide_index=True,
                    use_container_width=True
                )

            # Reset file pointer and load/score data with progress
            uploaded_file.seek(0)

            # Show progress for large files
            status_text = st.empty()
            status_text.text("Classifying segments with AI...")

            df = load_and_score_uploaded_file(uploaded_file, use_llm=True)
            df = add_revenue_bucket(df)

            status_text.empty()
            st.sidebar.success(f"Scored {len(df)} accounts")

            except Exception as e:
                st.sidebar.error(f"Error loading file: {str(e)}")
                df = None
    else:
        st.info("Please upload an Excel or CSV file to view the dashboard.")
        return

    if df is None:
        return

    # === FILTERS (Sidebar) ===
    st.sidebar.divider()
    st.sidebar.title("Filters")

    # Tier filter
    tier_filter = st.sidebar.multiselect(
        "Tier",
        options=[1, 2, 3],
        default=[1, 2, 3],
        format_func=lambda x: f"Tier {x}"
    )

    # Segment filter
    if 'Segment' in df.columns:
        segments = sorted([s for s in df['Segment'].dropna().unique().tolist() if s and str(s) != 'nan'])
        segment_filter = st.sidebar.multiselect(
            "Segment",
            options=segments,
            default=segments
        )
    else:
        segment_filter = []

    # End Customer Type filter (NEW)
    if 'End Customer Type' in df.columns:
        customer_types = [ct for ct in df['End Customer Type'].dropna().unique().tolist()
                         if ct and str(ct) != 'nan']
        customer_type_filter = st.sidebar.multiselect(
            "End Customer Type",
            options=customer_types,
            default=customer_types
        )
    else:
        customer_type_filter = []

    # Money Flow filter
    money_flow_filter = st.sidebar.selectbox(
        "Money Flow Today",
        options=["All", "Yes", "No"]
    )

    # Warmth filter (NEW)
    warmth_filter = st.sidebar.multiselect(
        "Warmth",
        options=['Hot', 'Warm', 'Cold'],
        default=['Hot', 'Warm', 'Cold']
    )

    # Apply filters
    filtered_df = df.copy()

    if tier_filter:
        filtered_df = filtered_df[filtered_df['Tier'].isin(tier_filter)]

    if segment_filter and 'Segment' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['Segment'].isin(segment_filter)]

    if customer_type_filter and 'End Customer Type' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['End Customer Type'].isin(customer_type_filter)]

    if money_flow_filter == "Yes":
        filtered_df = filtered_df[filtered_df['Money Flow Today'] == True]
    elif money_flow_filter == "No":
        filtered_df = filtered_df[filtered_df['Money Flow Today'] == False]

    if warmth_filter and 'Warmth' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['Warmth'].isin(warmth_filter)]

    # === KPI CARDS ===
    col1, col2, col3 = st.columns(3)

    with col1:
        tier1_count = len(filtered_df[filtered_df['Tier'] == 1])
        st.metric("Tier 1 Accounts", tier1_count)

    with col2:
        tier2_count = len(filtered_df[filtered_df['Tier'] == 2])
        st.metric("Tier 2 Accounts", tier2_count)

    with col3:
        tier3_count = len(filtered_df[filtered_df['Tier'] == 3])
        st.metric("Tier 3 Accounts", tier3_count)

    st.divider()

    # === TOP 10 ACCOUNTS SECTION ===
    st.markdown("### Top 10 Accounts to Reach Out To")
    st.caption("Tier 1 accounts sorted by Warmth (Hot first) and Fit Score")

    top_10 = get_top_10_accounts(filtered_df)

    if len(top_10) > 0:
        top_10_display = top_10[[
            'Company Name', 'Segment', 'Subsegment', 'Revenue Bucket',
            'End Customer Type', 'Money Flow Today', 'Fit_Score', 'Tier', 'Warmth'
        ]].copy()

        top_10_display['Money Flow Today'] = top_10_display['Money Flow Today'].apply(
            lambda x: "Yes" if x else "No"
        )

        # Style the warmth column
        def style_warmth(val):
            if val == 'Hot':
                return 'background-color: #ff6b6b; color: white'
            elif val == 'Warm':
                return 'background-color: #ffd93d'
            return 'background-color: #e0e0e0'

        st.dataframe(
            top_10_display,
            use_container_width=True,
            hide_index=True,
            height=min(400, 50 + len(top_10_display) * 35)
        )
    else:
        st.info("No Tier 1 accounts match the current filters.")

    st.divider()

    # === MAIN TABLE ===
    st.markdown("### All Accounts")
    st.caption(f"Showing {len(filtered_df)} accounts")

    # Sort the dataframe
    sorted_df = sort_dataframe(filtered_df)

    # Prepare display columns
    display_columns = [
        'Company Name', 'Segment', 'Subsegment', 'Revenue Bucket',
        'End Customer Type', 'Money Flow Today', 'Total Funding',
        'Num Employees', 'Fit_Score', 'Tier', 'Warmth'
    ]

    # Only include columns that exist
    display_columns = [col for col in display_columns if col in sorted_df.columns]

    display_df = sorted_df[display_columns].copy()

    # Format columns
    if 'Money Flow Today' in display_df.columns:
        display_df['Money Flow Today'] = display_df['Money Flow Today'].apply(
            lambda x: "Yes" if x else "No"
        )

    if 'Total Funding' in display_df.columns:
        display_df['Total Funding'] = display_df['Total Funding'].apply(format_currency)

    if 'Num Employees' in display_df.columns:
        display_df['Num Employees'] = display_df['Num Employees'].apply(
            lambda x: f"{int(x):,}" if pd.notna(x) else "-"
        )

    # Rename columns for cleaner display
    column_rename = {
        'Company Name': 'Company',
        'Revenue Bucket': 'Revenue',
        'End Customer Type': 'Customer Type',
        'Money Flow Today': 'Money Flow',
        'Total Funding': 'Funding',
        'Num Employees': 'Employees',
        'Fit_Score': 'Score'
    }
    display_df = display_df.rename(columns=column_rename)

    st.dataframe(
        display_df,
        use_container_width=True,
        height=600,
        hide_index=True
    )

    # === SCORE BREAKDOWN (Optional) ===
    with st.expander("Score Breakdown Details"):
        st.markdown("""
        **Scoring Components (Max 13 points):**

        | Component | Points | Criteria |
        |-----------|--------|----------|
        | Revenue | 0-4 | $5B+=4, $100M+=2, $10M+=1 |
        | Customer Type | 0-3 | B2B=3, Both=2, B2C=0 |
        | Money Flow | 0-2 | Processing payments=2, No=0 |
        | Segment | 0-2 | Native=2, Adjacent=1, Other=0 |
        | Funding | 0-1 | $200M+ OR late stage=1 |
        | Size | 0-1 | 200+ employees=1 |

        **Tier Assignment:**
        - Tier 1: Score >= 9
        - Tier 2: Score 6-8
        - Tier 3: Score <= 5

        **Warmth Calculation:**
        - Hot: 2+ opportunities AND last activity within the last 12 months
        - Warm: Exactly 1 opportunity with last activity within the last 12 months
        - Cold: Everything else
        """)


if __name__ == "__main__":
    main()
