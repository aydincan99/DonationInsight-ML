from __future__ import annotations

import pandas as pd


def run_donation_analysis(df: pd.DataFrame) -> dict:
    """
    Compute required donation analytics from the dataset.
    """
    # 1) Toplam bağış miktarı
    total_donation_amount = float(df["donation_amount"].sum())

    # 2) Şehir bazında ortalama bağış
    avg_donation_by_city = df.groupby("city", as_index=False)["donation_amount"].mean().sort_values(
        by="donation_amount", ascending=False
    )

    # 3) En yaygın bağış türü (one-time / monthly)
    most_common_donation_type = str(df["donation_type"].mode().iloc[0])

    # 4) Aylık trend: her ayın toplam bağış tutarını hesaplayalım
    monthly_trends = df.copy()
    monthly_trends["year_month"] = monthly_trends["donation_date"].dt.to_period("M").astype(str)
    monthly_trends = (
        monthly_trends.groupby("year_month", as_index=False)["donation_amount"].sum().sort_values(by="year_month")
    )

    return {
        "total_donation_amount": total_donation_amount,
        "avg_donation_by_city": avg_donation_by_city,
        "most_common_donation_type": most_common_donation_type,
        "monthly_trends": monthly_trends,
    }
