#------------------------------------------------------------------------------
# Imports and numerical constraints
#------------------------------------------------------------------------------
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Count = Annotated[float, Field(
    ge=0, multiple_of=1, allow_inf_nan=False
)]

NonNegative = Annotated[float, Field(
    ge=0, allow_inf_nan=False
)]

Binary = Annotated[float, Field(
    ge=0, le=1, multiple_of=1
)]

MAX_BATCH_SIZE = 1000


#------------------------------------------------------------------------------
# Point-in-time model input schema
#------------------------------------------------------------------------------
class SessionFeatures(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    # Session engagement
    n_events: Annotated[Count, Field(ge=5)]
    n_distinct_event_names: Annotated[Count, Field(ge=1)]
    elapsed_seconds_at_score: NonNegative
    scoring_bucket_events: Annotated[Count, Field(ge=1)]
    session_start_observed_at_score: Binary

    engagement_time_msec_sum: NonNegative
    n_events_with_engagement: Count
    events_per_event_type: NonNegative
    engagement_time_per_event: NonNegative

    # Event activity
    n_page_views: Count
    n_product_views: Count
    n_item_selections: Count
    n_cart_additions: Count

    # Funnel progression
    reached_view_item: Binary
    reached_add_to_cart: Binary
    t_view_to_cart_sec: NonNegative | None

    # Item activity
    n_item_rows: Count
    n_distinct_items: Count
    n_distinct_item_categories: Count
    avg_item_price: NonNegative | None
    max_item_price: NonNegative | None
    n_items_with_price: Count
    has_item_activity: Binary
    item_rows_per_distinct_item: NonNegative

    # Customer context
    ga_session_number: Annotated[Count, Field(ge=1)] | None
    is_returning_customer: Binary | None

    # Temporal features
    score_hour: Annotated[Count, Field(le=23)]
    score_day_of_week: Annotated[Count, Field(ge=1, le=7)]
    is_weekend: Binary

    # Categorical context
    device_category: str | None
    device_os: str | None
    device_browser: str | None
    geo_country: str | None
    geo_region: str | None
    channel_source: str | None
    channel_medium: str | None

    #--------------------------------------------------------------------------
    # Validate relationships between related features
    #--------------------------------------------------------------------------
    @model_validator(mode="after")
    def check_feature_consistency(self):

        if self.scoring_bucket_events > self.n_events:
            raise ValueError("Scoring bucket exceeds event count")

        if self.n_events - self.scoring_bucket_events >= 5:
            raise ValueError("Invalid fifth-event scoring landmark")

        if self.n_distinct_event_names > self.n_events:
            raise ValueError("Distinct event count exceeds total events")

        if self.n_events_with_engagement > self.n_events:
            raise ValueError("Engagement count exceeds total events")

        event_counts = [
            self.n_page_views, self.n_product_views,
            self.n_item_selections, self.n_cart_additions
        ]

        if sum(event_counts) > self.n_events:
            raise ValueError("Activity counts exceed total events")

        if max(
            self.n_distinct_items,
            self.n_distinct_item_categories,
            self.n_items_with_price
        ) > self.n_item_rows:
            raise ValueError("Invalid item counts")

        if self.has_item_activity != int(self.n_item_rows > 0):
            raise ValueError("Inconsistent item activity indicator")

        if self.reached_view_item != int(self.n_product_views > 0):
            raise ValueError("Inconsistent product view indicator")

        if self.reached_add_to_cart != int(self.n_cart_additions > 0):
            raise ValueError("Inconsistent cart indicator")

        if (
            self.avg_item_price is not None
            and self.max_item_price is not None
            and self.avg_item_price > self.max_item_price + 1e-9
        ):
            raise ValueError("Average item price exceeds maximum")

        return self
