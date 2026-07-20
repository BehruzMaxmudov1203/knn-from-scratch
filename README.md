# 🩺 K-Nearest Neighbors (KNN) from Scratch in Python

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Libraries](https://img.shields.io/badge/dependencies-numpy%20%7C%20matplotlib%20%7C%20scikit--learn-green.svg)](#)

Ushbu loyiha **K-Nearest Neighbors (KNN)** algoritmini Python dasturlash tilida, mutlaqo noldan (hech qanday tayyor ML kutubxonalarisiz) yozilgan va toza paketlar (packages) tizimiga ajratilgan realizatsiyasidir. Model standard va custom datasetlarda (masalan, breast cancer) o'qitilib, turli xil masofa o'lchovlari (metrics) va qo'shnilar soni ($K$) bo'yicha tahlil qilingan.

---

## 📁 Loyiha Tuzilishi (Project Structure)

Loyiha sodda, tushunarli va kengaytiriladigan paketlar tizimiga ajratilgan:

```text
KNN/
├── models/                   # Model va o'qitish paketlari
│   ├── __init__.py           # Paketni import qilish sozlamalari
│   ├── knn.py                # KNN algoritmining custom klassi
│   └── train.py              # Modelni train qilish va baholash funksiyalari
├── utils/                    # Yordamchi paketlar
│   ├── __init__.py           
│   ├── data_loader.py        # Datasetlarni yuklovchi modul
│   └── helpers.py            # Train/test split, normallashtirish va metric hisoblagichlar
├── visualization/            # Grafiklar chizish paketi
│   ├── __init__.py           
│   └── plotter.py            # Matplotlib asosida chizilgan vizualizatsiya grafiklari
├── reports/                  # Tahlil natijalari va grafik rasmlari
│   ├── data_distribution.png
│   ├── scatter_2d.png
│   ├── elbow_method.png
│   ├── metrics_comparison.png
│   └── confusion_matrix.png
├── config.py                 # Loyiha sozlamalari va giperparametrlari
├── main.py                   # Loyihani ishga tushirish uchun asosiy kirish nuqtasi
├── requirements.txt          # Kerakli kutubxonalar ro'yxati
└── .gitignore                # Git versiyalar nazoratidan chetda qoldiriladigan fayllar
```

---

## 🚀 Loyihani Ishga Tushirish va O'rnatish

### 1. Loyihani yuklab oling va virtual muhit yarating:
```bash
git clone https://github.com/BehruzMaxmudov1203/knn-from-scratch.git
cd knn-from-scratch
python -m venv venv
venv\Scripts\activate  # Windows uchun
# source venv/bin/activate  # macOS/Linux uchun
```

### 2. Kerakli kutubxonalarni o'rnating:
```bash
pip install -r requirements.txt
```

### 3. Dasturni ishga tushiring:
```bash
python main.py
```

---

## 📊 Natijalar va Vizualizatsiyalar (Results & Visualizations)

Loyihamiz Breast Cancer ma'lumotlar to'plami asosida sinovdan o'tkazilganda quyidagi natijalar va tahliliy grafiklar olindi:

### 1. Klasslar Taqsimoti (Class Distribution)
Dataset tarkibidagi xavfli (malignant) va xavfsiz (benign) o'smalar nisbati quyidagi grafikda aks etgan. Bu modelning ma'lumotlar balansi haqida tushuncha beradi.
<p align="center">
  <img src="reports/data_distribution.png" width="70%" alt="Klasslar Taqsimoti" />
</p>

### 2. Xususiyatlar Bo'yicha 2D Vizualizatsiya (2D Scatter Plot)
Xususiyatlar o'lchami yuqori bo'lganligi sababli, dastlabki ikki xususiyat bo'yicha klasslar taqsimoti tekislikda vizualizatsiya qilindi.
<p align="center">
  <img src="reports/scatter_2d.png" width="80%" alt="2D Vizualizatsiya" />
</p>

### 3. Optimal K-qiymatini Tanlash (Elbow Method)
Turli $K$ (qo'shnilar soni) qiymatlarida model aniqligining o'zgarishi. Grafikdan ko'rishimiz mumkinki, eng yuqori aniqlik **$K = 8$** qiymatida erishilgan ($96.46\%$).
<p align="center">
  <img src="reports/elbow_method.png" width="80%" alt="Elbow Method" />
</p>

### 4. Masofa Metrikalarini Solishtirish (Metrics Comparison)
Turli xil masofa hisoblash metrikalarining model aniqligiga ta'siri:
- Euclidean
- Manhattan
- Minkowski ($p=3$)
- Cosine (Eng yaxshi natija: $96.46\%$)
<p align="center">
  <img src="reports/metrics_comparison.png" width="80%" alt="Metriclar Solishtiruvi" />
</p>

### 5. Confusion Matrix (Xatoliklar matritsasi)
Modelning har bir klass bo'yicha qilgan to'g'ri va noto'g'ri bashoratlari jadvali ($K=5$ va Euclidean masofa metricasi bo'yicha):
<p align="center">
  <img src="reports/confusion_matrix.png" width="70%" alt="Confusion Matrix" />
</p>

---

## 📝 Yakuniy Xulosa va Metrikalar

Breast Cancer datasetining test qismida model quyidagi yakuniy ko'rsatkichlarni ko'rsatdi:

| Parametr / Metrika | Ko'rsatkich / Qiymat |
| :--- | :--- |
| **Optimal K qo'shnilar soni** | `K = 8` |
| **Eng yaxshi masofa metrikasi** | `Cosine distance` |
| **Maksimal Test Aniqligi (Accuracy)** | **`96.46%`** |
| **Modelni o'qitish vaqti** | `< 0.0001 sekund` (xotirada saqlash) |
| **Bashorat qilish vaqti** | `~0.18 sekund` |

Ushbu custom KNN algoritmi scikit-learn kutubxonasi bilan bir xil aniqlikda va toza o'zbek tilidagi tushuntirishlar bilan ishlaydi.

---

## 🛡 Litsenziya

Ushbu loyiha [MIT](LICENSE) litsenziyasi ostida yaratilgan.
