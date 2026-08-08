"""test_membership_model.py — 会员体系模型测试。

Source: plan/membership step 1, AC-1/2/3
"""
import pytest
from datetime import datetime

from app.business.models import User, MembershipBenefit, Coupon


# AC-1: MembershipBenefit 表字段完整
def test_ac1_membership_benefit_fields():
    """AC-1: MembershipBenefit 含 vip_level/discount_rate/priority_support/free_shipping/description"""
    b = MembershipBenefit(
        vip_level="gold",
        discount_rate=0.9,
        priority_support=True,
        free_shipping=True,
        description="金卡会员权益",
    )
    assert b.vip_level == "gold"
    assert b.discount_rate == 0.9
    assert b.priority_support is True
    assert b.free_shipping is True
    assert b.description == "金卡会员权益"


# AC-2: User 表加 points 字段,默认 0
def test_ac2_user_points_default_zero():
    """AC-2: User 表加 points 字段,默认 0"""
    u = User(user_id="testU", name="测试", phone="13800000000")
    assert u.points == 0
    u2 = User(user_id="testU2", name="测试2", phone="13800000001", points=500)
    assert u2.points == 500


# AC-3: Coupon 表字段完整
def test_ac3_coupon_fields():
    """AC-3: Coupon 含 coupon_id/user_id/amount/status/expires_at/min_spend"""
    c = Coupon(
        coupon_id="CPN001",
        user_id="userA",
        amount=50.0,
        status="active",
        expires_at=datetime(2026, 12, 31),
        min_spend=200.0,
    )
    assert c.coupon_id == "CPN001"
    assert c.user_id == "userA"
    assert c.amount == 50.0
    assert c.status == "active"
    assert c.expires_at == datetime(2026, 12, 31)
    assert c.min_spend == 200.0


def test_ac3_coupon_status_default_active():
    """AC-3: Coupon status 默认 active"""
    c = Coupon(
        coupon_id="CPN002",
        user_id="userB",
        amount=30.0,
        expires_at=datetime(2026, 12, 31),
    )
    assert c.status == "active"


def test_ac3_coupon_min_spend_default_zero():
    """AC-3: Coupon min_spend 默认 0"""
    c = Coupon(
        coupon_id="CPN003",
        user_id="userC",
        amount=10.0,
        expires_at=datetime(2026, 12, 31),
    )
    assert c.min_spend == 0.0
