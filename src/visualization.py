from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def create_visualizations(df: pd.DataFrame, monthly_trends: pd.DataFrame, output_dir: Path) -> None:
    """
    Create and save required charts:
    - Bar chart: donations by city
    - Line chart: monthly trends
    - Pie chart: payment methods
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Şehir bazında toplam bağışlar (bar chart)
    city_donations = df.groupby("city")["donation_amount"].sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    city_donations.plot(kind="bar")
    plt.title("Total Donations by City")
    plt.xlabel("City")
    plt.ylabel("Total Donation Amount")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "donations_by_city.png", dpi=140)
    plt.close()

    # Aylık trend (line chart)
    plt.figure(figsize=(12, 6))
    plt.plot(monthly_trends["year_month"], monthly_trends["donation_amount"], marker="o", linewidth=1.6, markersize=3)
    plt.title("Monthly Donation Trends")
    plt.xlabel("Month")
    plt.ylabel("Total Donation Amount")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "monthly_donation_trends.png", dpi=140)
    plt.close()

    # Ödeme yöntemi dağılımı (pie chart)
    payment_counts = df["payment_method"].value_counts()
    plt.figure(figsize=(7, 7))
    plt.pie(payment_counts.values, labels=payment_counts.index, autopct="%1.1f%%", startangle=90)
    plt.title("Payment Method Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "payment_methods_pie.png", dpi=140)
    plt.close()
