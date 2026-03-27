from __future__ import annotations

from pathlib import Path

from src.analysis import run_donation_analysis
from src.data_generation import generate_synthetic_donation_data
from src.modeling import train_repeat_donor_model
from src.visualization import create_visualizations


def main() -> None:
    # Define project folders and output files.
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    src_dir = project_root / "src"
    models_dir = project_root / "models"
    charts_dir = data_dir / "charts"
    csv_path = data_dir / "donations.csv"
    model_path = models_dir / "model.pkl"

    # Ensure required project folders exist.
    data_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("DonationInsight-ML | Humanitarian Donation Analysis and Prediction")
    print("=" * 72)

    # 1) Generate synthetic dataset and save to CSV.
    df = generate_synthetic_donation_data(num_rows=6000, random_state=42)
    df.to_csv(csv_path, index=False)
    print(f"\n1) Dataset generated with {len(df)} rows and saved to: {csv_path}")

    # 2) Run required data analysis.
    analysis_results = run_donation_analysis(df)
    print(f"\n2) Total donation amount: {analysis_results['total_donation_amount']:.2f}")
    print("\nAverage donation by city:")
    print(analysis_results["avg_donation_by_city"].to_string(index=False))
    print(f"\nMost common donation type: {analysis_results['most_common_donation_type']}")

    print("\nMonthly donation trends (first 12 months):")
    print(analysis_results["monthly_trends"].head(12).to_string(index=False))

    # 3) Create required charts and save them as images.
    create_visualizations(df, analysis_results["monthly_trends"], charts_dir)
    print(f"\n3) Visualizations saved to: {charts_dir}")

    # 4) Train and evaluate classification model for repeat donor prediction.
    model_results = train_repeat_donor_model(df, model_path=model_path, random_state=42)
    print(f"\n4) Model accuracy: {model_results['accuracy']:.4f}")
    print("\nClassification report:")
    print(model_results["classification_report"])
    print("Confusion matrix:")
    print(model_results["confusion_matrix"])
    print(f"\nTrained model saved to: {model_results['model_path']}")

    print("\nProject completed successfully.")
    print("This workflow demonstrates ML + social impact for humanitarian support.")


if __name__ == "__main__":
    main()
