# DonationInsight ML

İnsani yardım kuruluşları için bağış verilerini analiz eden ve tekrar bağışçı davranışını makine öğrenmesi ile tahmin eden uçtan uca veri bilimi platformu. Sentetik bağış verisi üretimi, görselleştirme ve sınıflandırma modeli tek pipeline içinde sunulur.

**Teknolojiler:** Python · Streamlit · Pandas · scikit-learn · Matplotlib

---

## Geliştirici

**Aydın Candemiır**

---

## Özellikler

- Sentetik bağış veri seti üretimi (6000+ kayıt)
- Şehir, ay, kampanya ve ödeme yöntemi bazlı analitik metrikler
- Görselleştirme: şehir dağılımı, aylık trend, ödeme yöntemi dağılımı
- **Tekrar bağışçı tahmini** — RandomForest sınıflandırma (accuracy, confusion matrix)
- Streamlit dashboard ile parametre kontrolü ve tek tıkla pipeline çalıştırma
- CLI tabanlı tam pipeline (`main.py`)

---

## Gereksinimler

- Python 3.10 veya üzeri
- İlk kurulumda internet bağlantısı

---

## Kurulum

```bash
git clone https://github.com/aydincan99/DonationInsight-ML.git
cd DonationInsight-ML
python -m venv .venv
```

**Windows:** `.venv\Scripts\activate`  
**macOS / Linux:** `source .venv/bin/activate`

```bash
python -m pip install -U pip
python -m pip install -r requirements.txt
```

---

## Çalıştırma

### Web arayüzü

```bash
python -m streamlit run app.py
```

Tarayıcı: **http://localhost:8501**

### Komut satırı pipeline

```bash
python main.py
```

Veri seti, grafikler ve eğitilmiş model dosyaları `data/` ve `models/` altında oluşturulur.

---

## Proje yapısı

| Dosya / klasör | Açıklama |
|---|---|
| `app.py` | Streamlit dashboard |
| `main.py` | CLI pipeline (üretim → analiz → model) |
| `src/data_generation.py` | Sentetik bağış verisi |
| `src/analysis.py` | Analitik metrikler |
| `src/visualization.py` | Grafik üretimi |
| `src/modeling.py` | Tekrar bağış sınıflandırma modeli |
| `data/` | Üretilen CSV ve grafikler |
| `models/` | Eğitilmiş model dosyası |

---

## Lisans

Eğitim ve portfolyo amaçlıdır.
