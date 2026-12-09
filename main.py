import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re

st.set_page_config(page_title="Car Price Inference App", layout="wide")
st.title("🚗 Приложение для оценки стоимости автомобилей")

MODEL_PATH = "model.pkl"

def clean_mileage(x):
    if pd.isna(x) or str(x).strip() == "": return np.nan
    val = str(x).split()[0]
    return float(val) if val.replace('.', '', 1).isdigit() else np.nan

def clean_engine(x):
    if pd.isna(x) or str(x).strip() == "": return np.nan
    val = str(x).split()[0]
    return float(val) if val.isdigit() else np.nan

def clean_max_power(x):
    if pd.isna(x) or str(x).strip() == "": return np.nan
    val = str(x).split()[0]
    try: return float(val)
    except: return np.nan

def parse_torque_and_rpm(x):
    if pd.isna(x) or str(x).strip() == "":
        return np.nan, np.nan
    s = str(x).lower().replace(',', '')
    torque_match = re.search(r'([\d.]+)\s*(nm|kgm)', s)
    rpm_match = re.search(r'(\d+)\s*(?:-\s*\d+)?\s*rpm', s)
    if not rpm_match:
         rpm_match = re.search(r'@\s*([\d.]+)', s)
    torque_val = np.nan
    if torque_match:
        val = float(torque_match.group(1))
        unit = torque_match.group(2)
        if unit == 'kgm': val *= 9.80665
        torque_val = val
    rpm_val = np.nan
    if rpm_match:
        try: rpm_val = float(rpm_match.group(1))
        except: pass
    return torque_val, rpm_val

def preprocess_raw_dataframe(df_raw):
    df_out = df_raw.copy()
    if 'mileage' in df_out.columns: df_out['mileage'] = df_out['mileage'].apply(clean_mileage)
    if 'engine' in df_out.columns: df_out['engine'] = df_out['engine'].apply(clean_engine)
    if 'max_power' in df_out.columns: df_out['max_power'] = df_out['max_power'].apply(clean_max_power)
    if 'torque' in df_out.columns:
        torques, rpms = [], []
        for val in df_out['torque']:
            t, r = parse_torque_and_rpm(val)
            torques.append(t)
            rpms.append(r)
        df_out['torque'] = torques
        df_out['max_torque_rpm'] = rpms
    return df_out

@st.cache_resource
def load_local_artifacts(path):
    if not os.path.exists(path):
        return None, f"Критическая ошибка: файл '{path}' не найден в папке с кодом!"
    try:
        with open(path, "rb") as f: artifacts = pickle.load(f)
        return artifacts, None
    except Exception as e:
        return None, f"Ошибка чтения локального pickle-файла: {e}"

artifacts, error_msg = load_local_artifacts(MODEL_PATH)
if error_msg:
    st.error(error_msg)
    st.stop()

model = artifacts['model']
scaler = artifacts['scaler']
ohe = artifacts['ohe']
medians = artifacts['medians']

st.sidebar.success("[+] Все ML-компоненты предобработки и модель загружены!")

def apply_custom_features(df):
    """Генерация полиномиальных и бинарных признаков"""
    df_out = df.copy()
    eps = 1e-5
    df_out['year_2'] = df_out['year'] ** 2
    df_out['year_per_km'] = df_out['year'] / (df_out['km_driven'] + eps)
    df_out['flag_year_gt_2005'] = (df_out['year'] > 2005).astype(int)
    df_out['inv_km_driven'] = 1 / (df_out['km_driven'] + eps)
    df_out['flag_km_gt_120k'] = (df_out['km_driven'] > 120000).astype(int)
    df_out['km_per_max_torque_rpm'] = df_out['km_driven'] / (df_out['max_torque_rpm'] + eps)
    df_out['flag_mileage_gt_12'] = (df_out['mileage'] > 12).astype(int)
    df_out['engine_2'] = df_out['engine'] ** 2
    df_out['flag_engine_gt_1700'] = (df_out['engine'] > 1700).astype(int)
    df_out['max_power_2'] = df_out['max_power'] ** 2
    df_out['torque_2'] = df_out['torque'] ** 2
    df_out['torque_per_max_torque_rpm'] = df_out['torque'] / (df_out['max_torque_rpm'] + eps)
    return df_out

st.sidebar.header("Загрузка компонентов")
uploaded_csv = st.sidebar.file_uploader("Загрузите CSV-файл с признаками", type=["csv"])

df_csv_raw = None
if uploaded_csv is not None:
    try:
        df_csv_raw = pd.read_csv(uploaded_csv)
        st.sidebar.success(f"[+] CSV успешно загружен! Строк: {df_csv_raw.shape[0]}")
    except Exception as e:
        st.sidebar.error(f"Ошибка чтения CSV: {e}")

def pipeline_transform(df_input):
    """Проводит датафрейм через все стадии: очистка строк, fillna, генерация фичей, OHE, Scaling"""
    df_proc = preprocess_raw_dataframe(df_input)
    
    cols_to_impute = ['max_torque_rpm', 'torque', 'mileage', 'engine', 'max_power']
    for col in cols_to_impute:
        df_proc[f"{col}_is_nan"] = df_proc[col].isna().astype(int)
        df_proc[col] = df_proc[col].fillna(medians[col])
        
    drop_cols = ["seats", "selling_price"] if "selling_price" in df_proc.columns else ["seats"]
    df_num = df_proc.select_dtypes(include='number').drop(columns=drop_cols, errors='ignore')
    df_num_custom = apply_custom_features(df_num)
    
    cat_feats = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]
    df_cat = df_proc[cat_feats].astype(str)
    df_cat["name"] = df_cat["name"].str.split(" ").str[0]
    
    ohe_matrix = ohe.transform(df_cat)
    ohe_cols = ohe.get_feature_names_out(cat_feats)
    df_ohe = pd.DataFrame(ohe_matrix, columns=ohe_cols, index=df_input.index)
    
    fuel_ohe_cols = [col for col in ohe_cols if col.startswith('fuel_')]
    for fuel_col in fuel_ohe_cols:
        interaction_torque = f"torque_x_{fuel_col}"
        interaction_power = f"max_power_x_{fuel_col}"
        df_num_custom[interaction_torque] = df_ohe[fuel_col] * df_proc['torque']
        df_num_custom[interaction_power] = df_ohe[fuel_col] * df_proc['max_power']
        
    num_features_names = df_num_custom.columns
    scaled_matrix = scaler.transform(df_num_custom)
    df_num_scaled = pd.DataFrame(scaled_matrix, columns=num_features_names, index=df_input.index)
    
    X_final = pd.concat([df_num_scaled, df_ohe], axis=1)
    return X_final

mode = st.radio("Выберите способ подачи данных:", ["Ввод одного объекта вручную", "Пакетная обработка из CSV"])

if mode == "Ввод одного объекта вручную":
    st.subheader("📝 Заполните параметры автомобиля")
    
    input_cols = st.columns(4)
    with input_cols[0]:
        name_in = st.text_input("Марка и модель (Name)", "Maruti Swift Dzire VDI")
        year_in = st.number_input("Год выпуска (Year)", min_value=1980, max_value=2026, value=2015)
        km_in = st.number_input("Пробег (km_driven)", min_value=0, value=50000, step=5000)
    with input_cols[1]:
        fuel_in = st.selectbox("Тип топлива (Fuel)", ["Diesel", "Petrol", "CNG", "LPG"])
        seller_in = st.selectbox("Продавец (Seller_type)", ["Individual", "Dealer", "Trustmark Dealer"])
        trans_in = st.selectbox("Коробка (Transmission)", ["Manual", "Automatic"])
    with input_cols[2]:
        owner_in = st.selectbox("Владелец (Owner)", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"])
        mileage_in = st.text_input("Расход (Mileage)", "23.4 kmpl")
        engine_in = st.text_input("Двигатель (Engine)", "1248 CC")
    with input_cols[3]:
        power_in = st.text_input("Мощность (Max_power)", "74 bhp")
        torque_in = st.text_input("Крутящий момент (Torque)", "190Nm@ 2000rpm")
        seats_in = st.selectbox("Мест (Seats)", [4.0, 5.0, 6.0, 7.0, 8.0, 10.0])

    if st.button("🚀 Рассчитать стоимость автомобиля"):
        single_obj = {
            "name": name_in, "year": year_in, "km_driven": km_in, "fuel": fuel_in,
            "seller_type": seller_in, "transmission": trans_in, "owner": owner_in,
            "mileage": mileage_in, "engine": engine_in, "max_power": power_in,
            "torque": torque_in, "seats": seats_in
        }
        df_single = pd.DataFrame([single_obj])
        
        try:
            X_single_final = pipeline_transform(df_single)
            log_pred = model.predict(X_single_final)[0]
            pred_price = np.expm1(log_pred)
            st.metric(label="🎯 Оценочная стоимость автомобиля:", value=f"{pred_price:,.2f} ₽")
        except Exception as e:
            st.error(f"Ошибка во время расчета: {e}")

elif mode == "Пакетная обработка из CSV":
    if df_csv_raw is not None:
        with st.expander("Просмотр исходной таблицы (первые 5 строк)"):
            st.dataframe(df_csv_raw.head())

        if st.button("🚀 Запустить предсказание для всей таблицы"):
            with st.spinner("Выполняется полный пайплайн обработки признаков..."):
                try:
                    X_csv_final = pipeline_transform(df_csv_raw)
                    log_predictions = model.predict(X_csv_final)
                    predictions = np.expm1(log_predictions)
                    
                    df_results = df_csv_raw.copy()
                    df_results['Target_Prediction'] = predictions
                    
                    st.success("[+] Предсказания успешно рассчитаны!")
                    st.dataframe(df_results[['Target_Prediction'] + [c for c in df_results.columns if c != 'Target_Prediction']].head(20))
                    
                    csv_bytes = df_results.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Скачать CSV с предсказаниями",
                        data=csv_bytes,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )
                except Exception as e:
                    st.error(f"Ошибка пакетной обработки: {e}")
    else:
        st.info("Пожалуйста, загрузите CSV-файл на боковой панели для активации этого режима.")

st.header("📊 Визуализация распределения признаков")
tab1, tab2, tab3 = st.tabs(["Гистограммы (Разрезы)", "Матрица Pairplot", "Веса модели"])

with tab1:
    st.subheader("Распределения с мерами центральной тенденции")
    if df_csv_raw is not None:
        df_plots = preprocess_raw_dataframe(df_csv_raw)
        plot_cols = df_plots.select_dtypes(include='number').columns.tolist()
        if "selling_price" in plot_cols: plot_cols.remove("selling_price")
        if "seats" in plot_cols: plot_cols.remove("seats")
        
        num_cols = len(plot_cols)
        if num_cols > 0:
            rows = (num_cols + 2) // 3
            fig, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows))
            axes = axes.flatten() if num_cols > 1 else [axes]
            
            for i, col in enumerate(plot_cols):
                ax = axes[i]
                clean_data = df_plots[col].dropna()
                if len(clean_data) > 0:
                    sns.histplot(data=df_plots, x=col, kde=True, ax=ax)
                    mean = clean_data.mean()
                    median = clean_data.median()
                    mode_series = clean_data.mode()
                    mode = mode_series.iloc[0] if not mode_series.empty else mean
                    
                    ax.axvline(mean, color='red', linestyle='--', label=f'Mean: {mean:.2f}')
                    ax.axvline(median, color='green', linestyle='--', label=f'Median: {median:.2f}')
                    ax.axvline(mode, color='blue', linestyle=':', label=f'Mode: {mode:.2f}')
                    ax.set_title(col)
                    ax.legend()
                    
            for j in range(i + 1, len(axes)):
                fig.delaxes(axes[j])
                
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.info("Гистограммы станут доступны после загрузки CSV-файла.")

with tab2:
    st.subheader("Матрица диаграмм рассеяния (Pairplot)")
    if df_csv_raw is not None:
        st.caption("Внимание: на больших датасетах построение pairplot может занять некоторое время.")
        df_plots = preprocess_raw_dataframe(df_csv_raw)
        plot_cols = df_plots.select_dtypes(include='number').columns.tolist()
        if "selling_price" in plot_cols: plot_cols.remove("selling_price")
        
        if len(df_plots) > 300:
            st.warning("Данных много для pairplot. Визуализируется случайная выборка из 300 строк.")
            df_pair = df_plots[plot_cols].sample(n=300, random_state=42)
        else:
            df_pair = df_plots[plot_cols]
            
        with st.spinner("Отрисовка pairplot..."):
            g = sns.pairplot(data=df_pair.dropna(), diag_kind='hist')
            st.pyplot(g.fig)
            plt.close(g.fig)
    else:
        st.info("Матрица Pairplot станет доступна после загрузки CSV-файла.")

with tab3:
    st.subheader("Важность и веса признаков модели")
    weights = None
    try:
        dummy_raw = pd.DataFrame([{
            "name": "Maruti", "year": 2015, "km_driven": 10000, "fuel": "Petrol",
            "seller_type": "Individual", "transmission": "Manual", "owner": "First Owner",
            "mileage": "20.0 kmpl", "engine": "1000 CC", "max_power": "70 bhp", "torque": "100Nm", "seats": 5
        }])
        feature_names = pipeline_transform(dummy_raw).columns.tolist()
        
        if hasattr(model, "coef_"):
            weights = model.coef_.flatten()
            weight_title = "Коэффициенты линейной модели (Weights)"
        elif hasattr(model, "feature_importances_"):
            weights = model.feature_importances_
            weight_title = "Важность признаков (Feature Importances)"
            
        if weights is not None and len(weights) == len(feature_names):
            df_weights = pd.DataFrame({
                "Признак": feature_names,
                "Значение": weights
            }).sort_values(by="Значение", ascending=False)
            
            fig_w, ax_w = plt.subplots(figsize=(10, 12))
            sns.barplot(data=df_weights.head(30), x="Значение", y="Признак", ax=ax_w, palette="viridis")
            ax_w.set_title(f"{weight_title} (Топ-30 признаков из {len(feature_names)})")
            plt.tight_layout()
            
            st.pyplot(fig_w)
            plt.close(fig_w)
            st.dataframe(df_weights)
        else:
            st.info("Не удалось извлечь веса: модель не поддерживает `coef_` / `feature_importances_` или размерность не совпадает.")
    except Exception as e:
        st.info(f"Для визуализации весов требуется корректная структура артефактов в pickle: {e}")