# 🌊 NeelDrishti — Bay of Bengal Ocean Explorer

Predict **10 ocean conditions** for unreachable parts of the **Bay of Bengal** using just **4 inputs**: **Date, Water Depth, Latitude, and Longitude**.

| Study Area | Depth Range | Date Range | Real Accuracy (Argo Buoys) |
| :--- | :--- | :--- | :--- |
| 5°N–15°N, 80°E–92°E | 0.5 – 902.3 m | May 31 – Dec 31, 2023 | Temp **R² 0.98** · Salinity **R² 0.93** |

---

## Quick Setup (Windows)

> **Need:** Python **3.13** and Git.

### Step 1 — Download the project
```cmd
git clone https://github.com/Vansh936/NeelDrishti.git
cd NeelDrishti
```

### Step 2 — Install packages
```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Step 3 — Download & add the AI models
The **14 model files (`.joblib`)** are too large for GitHub (1.56 GB total), so they are stored separately.

1. Download all **14 `.joblib` files** from Google Drive:  
   **[Download NeelDrishti Models (Google Drive)](https://drive.google.com/drive/folders/17f1vgJFggIj9ovmu6Pvh1VUcaF3RcJ-8?usp=sharing)**

2. If Google Drive downloads them as a `.zip`, **extract it** first.

3. Create a folder named **`models`** inside your project folder (next to `app.py`).

4. Move all **14 `.joblib` files** into that `models` folder:
   ```text
   NeelDrishti/
   ├── app.py
   └── models/              <-- put all 14 files right here
       ├── chlorophyll_model.joblib
       ├── dissolved_oxygen_model.joblib
       ├── net_primary_production_model.joblib
       ├── nitrate_model.joblib
       ├── phosphate_model.joblib
       ├── salinity_model.joblib
       ├── silicate_model.joblib
       ├── temperature_model.joblib
       ├── u_current_model.joblib
       ├── v_current_model.joblib
       ├── so_rf_baseline.joblib
       ├── thetao_rf_baseline.joblib
       ├── uo_rf_baseline.joblib
       └── vo_rf_baseline.joblib
   ```

> **Note:** You do **not** need `SIH Dataset/` to run the app. Only the `models/` folder is required.

### Step 4 — Run the app
```cmd
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

---

## How to Use the App

1. **Overview** — See the Bay of Bengal map and what the project predicts.
2. **Predict Conditions** — Enter **Date, Depth, Latitude, and Longitude**, then click **Predict All 10 Ocean Parameters**. *(Optional: upload a CSV of nearby known ocean data to improve accuracy.)*
3. **Ocean Maps** — Pick a **Date** and **Depth** to view maps or current flow arrows across the Bay of Bengal.
4. **Depth Profiles** — Pick a **Location** and **Date** to see how ocean conditions change from surface to deep water.
5. **How the AI Works** — Check real accuracy scores, top factors driving each prediction, and baseline comparisons.
6. **About Project** — Short overview of the goal, data sources, and limits.

---

## Run Tests (Optional)
```cmd
.venv\Scripts\python.exe -m pytest tests -v
```

## More Details
- [Dataset & Accuracy Report](reports/dataset_and_accuracy_report.md)
- [Model Recovery Report](reports/model_recovery_report.md)
- [Architecture](reports/architecture.md)
- [Testing Report](reports/testing_report.md)
