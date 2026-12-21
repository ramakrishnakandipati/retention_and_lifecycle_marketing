"""Schemas (pydantic) for Orders, ClickstreamEvents, FrictionMetrics and API requests.

Target: $Y_i=\\mathbb{I}(\\exists\\, o_{i,2}: t(o_{i,2})\\in(T_0+\\Delta t,\\,T_0+60d])$.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

Domain = Literal["ecommerce", "hospitality"]

# ---- shared action vocabulary (index 0 = PAD) ----
VOCAB = [
    "<PAD>",
    "app_open", "browse_home", "search", "view_product", "add_to_cart", "wishlist",
    "track_delivery", "contact_support", "leave_review", "view_loyalty", "browse_new_category",
    "reorder_view", "view_returns",
    "view_booking", "online_checkin", "view_amenities", "browse_spa_dining",
    "contact_front_desk", "view_rebook_offer",
]
TOK = {t: i for i, t in enumerate(VOCAB)}
V = len(VOCAB)
DOMAIN_TOKENS = {
    "ecommerce": ["app_open", "browse_home", "search", "view_product", "add_to_cart", "wishlist", "track_delivery",
                  "contact_support", "leave_review", "view_loyalty", "browse_new_category", "reorder_view", "view_returns"],
    "hospitality": ["app_open", "browse_home", "search", "view_booking", "online_checkin", "view_amenities",
                    "browse_spa_dining", "contact_front_desk", "leave_review", "view_loyalty", "view_rebook_offer"],
}
FRICTION_TOKENS = ["track_delivery", "contact_support", "view_returns", "contact_front_desk"]
AFFINITY_TOKENS = ["add_to_cart", "wishlist", "browse_new_category", "reorder_view", "view_loyalty",
                   "view_rebook_offer", "browse_spa_dining", "leave_review", "view_amenities"]


class Order(BaseModel):
    customer_id: int
    order_idx: int
    order_ts: datetime
    order_value: float
    n_items: int = 1
    category_breadth: int = 1
    discount_frac: float = 0.0


class ClickstreamEvent(BaseModel):
    customer_id: int
    event_ts: datetime
    hours_since_t0: float
    action: str


class FrictionMetrics(BaseModel):
    customer_id: int
    promised_hours: float
    actual_hours: float
    sla_delta_hours: float  # actual - promised (delivery) / check-in wait over SLA (hospitality)
    issue_reported: int = 0


# ---- API payloads ----
class ClickEvent(BaseModel):
    action: str
    hours_since_t0: float = Field(0.0, ge=0)


class PredictRequest(BaseModel):
    domain: Domain
    customer_name: Optional[str] = "there"
    order_value: float = Field(60.0, ge=0)
    n_items: int = Field(2, ge=1)
    category_breadth: int = Field(2, ge=1, le=20)
    discount_frac: float = Field(0.1, ge=0, le=1)
    margin_pct: float = Field(0.35, ge=0, le=1)
    pltv_est: Optional[float] = Field(None, ge=0, description="revenue pLTV; default order_value*(2+0.4*breadth)")
    channel: Literal["organic", "paid", "referral"] = "organic"
    promised_hours: float = Field(72.0, ge=0)
    actual_hours: float = Field(80.0, ge=0)
    issue_reported: int = Field(0, ge=0, le=1)
    app_install_hour: Optional[float] = Field(None, ge=0, description="hours after T0 the app was installed; null = never")
    events: list[ClickEvent] = Field(default_factory=list)
    with_message: bool = False


class BatchRequest(BaseModel):
    customers: list[PredictRequest] = Field(..., min_length=1, max_length=20000)


class JourneyRequest(BaseModel):
    domain: Domain
    positive_drivers: list[str] = Field(default_factory=list)
    negative_drivers: list[str] = Field(default_factory=list)
