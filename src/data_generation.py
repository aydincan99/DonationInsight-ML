from __future__ import annotations

from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd


def _random_dates(start_date: datetime, end_date: datetime, size: int, rng: np.random.Generator) -> List[datetime]:
    """Generate random dates between start_date and end_date."""
    days_between = (end_date - start_date).days
    random_days = rng.integers(0, days_between + 1, size=size)
    return [start_date + timedelta(days=int(day)) for day in random_days]


def generate_synthetic_donation_data(num_rows: int = 6000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic donation dataset.

    Includes donor demographics, donation behavior, and campaign preferences.
    """
    rng = np.random.default_rng(random_state)

    cities = [
        "Istanbul",
        "Ankara",
        "Izmir",
        "Bursa",
        "Antalya",
        "Adana",
        "Konya",
        "Gaziantep",
        "Kocaeli",
        "Mersin",
    ]
    city_weights = np.array([0.25, 0.13, 0.11, 0.08, 0.08, 0.08, 0.07, 0.07, 0.07, 0.06])

    campaign_names = [
        "Earthquake Relief",
        "Flood Emergency Support",
        "Winter Aid",
        "Food Assistance",
        "Education Support",
        "Health Supplies",
        "Refugee Support",
        "Blood Donation Awareness",
    ]
    campaign_weights = np.array([0.24, 0.12, 0.12, 0.14, 0.10, 0.10, 0.10, 0.08])

    donation_types = np.array(["one-time", "monthly"])
    donation_type_weights = np.array([0.72, 0.28])

    payment_methods = np.array(["credit_card", "bank_transfer", "mobile"])
    payment_method_weights = np.array([0.58, 0.27, 0.15])

    # Yaş dağılımı (yaklaşık) + 18-80 aralığına kırpma
    ages = np.clip(rng.normal(loc=39, scale=12, size=num_rows).round().astype(int), 18, 80)
    selected_cities = rng.choice(cities, size=num_rows, p=city_weights)
    selected_campaigns = rng.choice(campaign_names, size=num_rows, p=campaign_weights)
    selected_donation_types = rng.choice(donation_types, size=num_rows, p=donation_type_weights)
    selected_payment_methods = rng.choice(payment_methods, size=num_rows, p=payment_method_weights)

    # Bağış miktarı: yaş ve bağış türüyle (biraz) ilişkili olsun diye çarpan kullanıyoruz.
    base_amount = rng.gamma(shape=2.2, scale=170, size=num_rows)
    type_multiplier = np.where(selected_donation_types == "monthly", 0.72, 1.0)
    age_multiplier = 0.78 + ((ages - 18) / (80 - 18)) * 0.42
    donation_amount = np.clip(base_amount * type_multiplier * age_multiplier, 25, 4000).round(2)

    start_date = datetime(2022, 1, 1)
    end_date = datetime(2025, 12, 31)
    donation_dates = _random_dates(start_date, end_date, num_rows, rng)

    # Tekrar bağış olasılığı: bağış türü, tutar, ödeme yöntemi gibi sinyallere göre ayarlanır.
    prob_repeat = (
        0.10
        + 0.36 * (selected_donation_types == "monthly").astype(float)
        + 0.18 * (donation_amount > 450).astype(float)
        + 0.07 * (selected_payment_methods == "bank_transfer").astype(float)
        + 0.05 * (ages >= 35).astype(float)
        + 0.04 * np.isin(selected_campaigns, ["Earthquake Relief", "Food Assistance"]).astype(float)
    )
    prob_repeat = np.clip(prob_repeat, 0.05, 0.92)
    is_repeat_donor = rng.binomial(n=1, p=prob_repeat, size=num_rows)

    df = pd.DataFrame(
        {
            "donor_id": np.arange(100000, 100000 + num_rows),
            "age": ages,
            "city": selected_cities,
            "donation_amount": donation_amount,
            "donation_date": pd.to_datetime(donation_dates),
            "donation_type": selected_donation_types,
            "payment_method": selected_payment_methods,
            "campaign_name": selected_campaigns,
            "is_repeat_donor": is_repeat_donor,
        }
    )

    return df
