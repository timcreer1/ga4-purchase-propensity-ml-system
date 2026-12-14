#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
import re

PROJECT_DIR = Path(__file__).resolve().parents[1]
SQL_DIR = PROJECT_DIR / "sql"
OUTPUT_DIR = PROJECT_DIR / "outputs/tables"

SOURCE_TABLE = "ga4-project-490603.ga4_capstone.events_base"
COHORT_TABLE = "ga4-project-490603.ga4_propensity_ml.session_cohort"
FEATURE_TABLE = "ga4-project-490603.ga4_propensity_ml.session_features"


#------------------------------------------------------------------------------
# Redirect the existing SQL towards temporary test tables
#------------------------------------------------------------------------------
def prepare_test_sql(file_name, destination, temp_name, replacements):

    sql = (SQL_DIR / file_name).read_text()

    pattern = (
        r"(?im)^CREATE\s+(?:OR\s+REPLACE\s+)?TABLE\s+"
        + re.escape(f"`{destination}`")
        + r"\s+AS\b"
    )

    sql, n = re.subn(
        pattern, f"CREATE TEMP TABLE {temp_name} AS", sql
    )

    if n != 1:
        raise ValueError(f"Unexpected CREATE TABLE statement: {file_name}")

    for source, target in replacements.items():
        sql = sql.replace(f"`{source}`", target)

    # Prevent accidental references to real BigQuery tables
    if "`ga4-project-490603." in sql:
        raise ValueError("Unexpected persistent table reference")

    return sql.strip().rstrip(";") + ";\n"


#------------------------------------------------------------------------------
# Create synthetic event sequences
#------------------------------------------------------------------------------
FIXTURE_SQL = """
CREATE TEMP TABLE fixture_events AS

SELECT
    user_pseudo_id,
    1 AS ga_session_id,

    UNIX_MICROS(TIMESTAMP('2020-11-10 10:00:00+00'))
        + offset_seconds * 1000000 AS event_timestamp,

    event_name,
    1 AS ga_session_number,
    100 AS engagement_time_msec,

    'desktop' AS device_category,
    'Macintosh' AS device_os,
    'Chrome' AS device_browser,
    'Australia' AS geo_country,
    'New South Wales' AS geo_region,

    'direct' AS ep_source,
    'none' AS ep_medium,

    IF(
        has_item,
        [STRUCT(
            'sku_1' AS item_id,
            'Product A' AS item_name,
            'Category A' AS item_category,
            20.0 AS price,
            1 AS quantity
        )],
        ARRAY<STRUCT<
            item_id STRING,
            item_name STRING,
            item_category STRING,
            price FLOAT64,
            quantity INT64
        >>[]
    ) AS items

FROM UNNEST([
    STRUCT('A' AS user_pseudo_id, 0 AS offset_seconds,
           'session_start' AS event_name, FALSE AS has_item),

    ('A', 0, 'page_view', FALSE),
    ('A', 2, 'view_item', TRUE),
    ('A', 8, 'add_to_cart', TRUE),
    ('A', 8, 'view_item_list', TRUE),
    ('A', 8, 'user_engagement', FALSE),

    ('B', 0, 'session_start', FALSE),
    ('B', 1, 'page_view', FALSE),
    ('B', 2, 'scroll', FALSE),
    ('B', 3, 'page_view', FALSE),
    ('B', 4, 'user_engagement', FALSE),

    ('C', 0, 'session_start', FALSE),
    ('C', 1, 'page_view', FALSE),
    ('C', 2, 'view_item', TRUE),
    ('C', 3, 'add_to_cart', TRUE),
    ('C', 4, 'purchase', TRUE),

    ('D', 0, 'session_start', FALSE),
    ('D', 3600, 'page_view', FALSE)
]);

-- Add future information without changing the observed prefix
CREATE TEMP TABLE fixture_events_mutated AS

SELECT * FROM fixture_events

UNION ALL

SELECT * REPLACE (
    event_timestamp + 120000000 AS event_timestamp,
    'purchase' AS event_name,
    'mobile' AS device_category,
    'future_source' AS ep_source,
    [STRUCT(
        'future_sku' AS item_id,
        'Future product' AS item_name,
        'Future category' AS item_category,
        999.0 AS price,
        10 AS quantity
    )] AS items
)
FROM fixture_events
WHERE user_pseudo_id = 'A'
    AND event_name = 'view_item'

UNION ALL

SELECT * REPLACE (
    event_timestamp + 1805000000 AS event_timestamp,
    'purchase' AS event_name
)
FROM fixture_events
WHERE user_pseudo_id = 'B'
    AND event_name = 'session_start';
"""


#------------------------------------------------------------------------------
# Validate eligibility, labels and complete feature invariance
#------------------------------------------------------------------------------
ASSERTIONS_SQL = """
ASSERT (
    SELECT COUNT(*) = 2 FROM cohort_original
) AS 'Incorrect original eligibility';

ASSERT (
    SELECT COUNT(*) = 2 FROM cohort_mutated
) AS 'Incorrect mutated eligibility';

ASSERT (
    SELECT COUNTIF(user_pseudo_id IN ('C', 'D')) = 0
    FROM cohort_original
) AS 'Ineligible sessions retained';

ASSERT (
    SELECT observed_event_count = 6
        AND scoring_bucket_events = 3
    FROM cohort_original
    WHERE user_pseudo_id = 'A'
) AS 'Timestamp bucket handling failed';

ASSERT (
    SELECT y_purchase_30m = 0
    FROM cohort_original
    WHERE user_pseudo_id = 'A'
) AS 'Incorrect original label';

ASSERT (
    SELECT y_purchase_30m = 1
    FROM cohort_mutated
    WHERE user_pseudo_id = 'A'
) AS 'Future purchase label failed';

ASSERT (
    SELECT y_purchase_30m = 0
    FROM cohort_mutated
    WHERE user_pseudo_id = 'B'
) AS 'Outside-horizon purchase incorrectly labelled';

ASSERT (
    SELECT n_item_rows = 0
        AND avg_item_price IS NULL
        AND max_item_price IS NULL
    FROM features_original
    WHERE user_pseudo_id = 'B'
) AS 'Missing item handling failed';

ASSERT (
    SELECT COUNT(*) = 2 FROM features_original
) AS 'Unexpected original feature count';

ASSERT (
    SELECT COUNT(*) = 2 FROM features_mutated
) AS 'Unexpected mutated feature count';

ASSERT (
    SELECT COUNT(*) = 0
    FROM (
        SELECT * FROM features_original
        EXCEPT DISTINCT
        SELECT * FROM features_mutated
    )
) AS 'Future events changed original features';

ASSERT (
    SELECT COUNT(*) = 0
    FROM (
        SELECT * FROM features_mutated
        EXCEPT DISTINCT
        SELECT * FROM features_original
    )
) AS 'Future events introduced different features';

SELECT
    'PASS' AS leakage_test_status,
    12 AS assertions_passed,
    2 AS eligible_sessions_tested,
    0 AS feature_differences;
"""


#------------------------------------------------------------------------------
# Assemble the complete BigQuery test script
#------------------------------------------------------------------------------
def main():

    blocks = [FIXTURE_SQL]

    for suffix, events in [
        ("original", "fixture_events"),
        ("mutated", "fixture_events_mutated")
    ]:

        cohort = f"cohort_{suffix}"
        features = f"features_{suffix}"

        blocks.append(prepare_test_sql(
            "04_session_cohort_create_table.sql",
            COHORT_TABLE, cohort,
            {SOURCE_TABLE: events}
        ))

        blocks.append(prepare_test_sql(
            "06_session_features_create_table.sql",
            FEATURE_TABLE, features,
            {
                SOURCE_TABLE: events,
                COHORT_TABLE: cohort
            }
        ))

    blocks.append(ASSERTIONS_SQL)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_DIR / "leakage_mutation_test.sql"
    path.write_text("\n\n".join(blocks))

    print("Generated:", path.name)
    print("Assertions: 12")
    print("Uses temporary synthetic tables only")


if __name__ == "__main__":
    main()
