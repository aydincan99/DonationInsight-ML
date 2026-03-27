from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.analysis import run_donation_analysis
from src.data_generation import generate_synthetic_donation_data
from src.modeling import train_repeat_donor_model
from src.visualization import create_visualizations


def _project_paths() -> dict[str, Path]:
    """Return absolute paths for project files."""
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    charts_dir = data_dir / "charts"
    models_dir = project_root / "models"

    return {
        "project_root": project_root,
        "data_dir": data_dir,
        "charts_dir": charts_dir,
        "models_dir": models_dir,
        "csv_path": data_dir / "donations.csv",
        "model_path": models_dir / "model.pkl",
    }


def _try_show_image(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Görsel bulunamadı: {path.name}")


def main() -> None:
    st.set_page_config(page_title="DonationInsight-ML", layout="centered")
    st.title("DonationInsight-ML (Kızılay benzeri insani yardım bağışı analizi)")
    st.caption("Sade Streamlit arayüzü: veri üretimi, analiz, grafikler ve tekrar bağış tahmini.")

    paths = _project_paths()
    paths["data_dir"].mkdir(parents=True, exist_ok=True)
    paths["charts_dir"].mkdir(parents=True, exist_ok=True)
    paths["models_dir"].mkdir(parents=True, exist_ok=True)

    with st.sidebar:
        st.header("Çalıştırma")
        num_rows = st.slider("Sözde veri satır sayısı", min_value=5000, max_value=20000, value=6000, step=500)
        random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)

        run_button = st.button("Veriyi üret + modeli eğit", type="primary")

    if not run_button:
        st.subheader("Hazır çıktıları göster")
        _try_show_image(paths["charts_dir"] / "donations_by_city.png", "Şehir Bazlı Bağışlar")
        _try_show_image(paths["charts_dir"] / "monthly_donation_trends.png", "Aylık Bağış Trendleri")
        _try_show_image(paths["charts_dir"] / "payment_methods_pie.png", "Ödeme Yöntemi Dağılımı")

        if paths["model_path"].exists():
            st.success(f"Model mevcut: {paths['model_path'].name}")
        else:
            st.info("Önce bir kez çalıştırıp modeli üretmen gerekiyor.")
        return

    with st.spinner("Pipeline çalışıyor: veri üretimi -> analiz -> grafik -> model..."):
        df = generate_synthetic_donation_data(num_rows=int(num_rows), random_state=int(random_state))
        df.to_csv(paths["csv_path"], index=False)

        analysis_results = run_donation_analysis(df)
        create_visualizations(df, analysis_results["monthly_trends"], paths["charts_dir"])

        model_results = train_repeat_donor_model(df, model_path=paths["model_path"], random_state=int(random_state))

    # ---- Results ----
    st.subheader("Özet Analiz")
    st.metric("Toplam bağış miktarı", f"{analysis_results['total_donation_amount']:.2f}")
    st.write(f"**En yaygın bağış türü:** {analysis_results['most_common_donation_type']}")

    st.subheader("Model Değerlendirme (Tekrar Bağış Tahmini)")
    st.metric("Accuracy", f"{model_results['accuracy']:.4f}")
    st.text_area("Classification Report", value=model_results["classification_report"], height=180)

    st.write("Confusion Matrix (TN/FP/FN/TP sırası)")
    st.code(model_results["confusion_matrix"])

    st.subheader("Görselleştirmeler")
    _try_show_image(paths["charts_dir"] / "donations_by_city.png", "Şehir Bazlı Bağışlar")
    _try_show_image(paths["charts_dir"] / "monthly_donation_trends.png", "Aylık Bağış Trendleri")
    _try_show_image(paths["charts_dir"] / "payment_methods_pie.png", "Ödeme Yöntemi Dağılımı")

    st.subheader("Sonuç Dosyaları")
    st.success(f"CSV: {paths['csv_path'].name}")
    st.success(f"Model: {paths['model_path'].name}")


if __name__ == "__main__":
    main()

