import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.impute import SimpleImputer

# Sahifa sozlamalari
st.set_page_config(
    page_title="Kredit olish imkoniyatini baholash (Decision Tree)",
    page_icon="🏦",
    layout="wide",
)

# Sun'iy (sintetik) ma'lumotlar yaratish funksiyasi
@st.cache_data
def generate_synthetic_data(n_samples=300, seed=42):
    np.random.seed(seed)
    daromad = np.random.randint(3_000_000, 35_000_000, n_samples)
    yosh = np.random.randint(20, 65, n_samples)
    ish_staji = np.clip(yosh - np.random.randint(18, 25, n_samples), 0, 40)
    mavjud_qarz = np.random.randint(0, 15_000_000, n_samples)
    kredit_summasi = np.random.randint(5_000_000, 150_000_000, n_samples)

    oylik_taxminiy_tolov = kredit_summasi / 24
    umumiy_yuklama = (mavjud_qarz + oylik_taxminiy_tolov) / daromad

    kredit_holati = np.where(
        (umumiy_yuklama < 0.55) & (ish_staji >= 1) & (yosh >= 21) & (yosh <= 60),
        1,
        0,
    )

    df = pd.DataFrame({
        "daromad": daromad,
        "yosh": yosh,
        "ish_staji": ish_staji,
        "mavjud_qarz": mavjud_qarz,
        "kredit_summasi": kredit_summasi,
        "kredit_holati": kredit_holati,
    })

    df.loc[5, "ish_staji"] = np.nan
    df.loc[18, "mavjud_qarz"] = np.nan
    return df

# Sessiya holatini boshqarish
if "df" not in st.session_state:
    st.session_state.df = generate_synthetic_data()
if "model" not in st.session_state:
    st.session_state.model = None
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "history" not in st.session_state:
    st.session_state.history = []

# Yon panel (Navigatsiya)
st.sidebar.title("🏦 Sun'iy Intellekt Loyihasi")
st.sidebar.markdown("**Mavzu №1:** Kredit olish imkoniyatini baholash")
st.sidebar.markdown("**Algoritm:** Qarorlar daraxti (*Decision Tree*)")
st.sidebar.divider()

menu = st.sidebar.radio(
    "Bo‘limni tanlang:",
    [
        "1. Bosh sahifa",
        "2. Ma’lumotlar va tayyorlash",
        "3. Modelni o‘qitish va baholash",
        "4. Bashorat va natijani izohlash",
        "5. Hisobot (CSV yuklab olish)",
    ],
)

st.sidebar.info(
    "⚠️ **Eslatma:** Ushbu ilova faqat o‘quv va simulyatsiya maqsadida yaratilgan. "
    "Haqiqiy bank qarori o‘rnini bosmaydi."
)

# ==========================================
# 1. BOSH SAHIFA
# ==========================================
if menu == "1. Bosh sahifa":
    st.title("🏦 Kredit olish imkoniyatini baholash tizimi")
    st.subheader("Qarorlar daraxti (Decision Tree) algoritmi asosidagi interaktiv web-ilova")

    st.info(
        "📌 **Muhim eslatma:** Ilovadagi standart ma’lumotlar bazasi **sun’iy (sintetik)** tarzda "
        "o‘quv maqsadida yaratilgan. Bankning haqiqiy maxfiy mijoz ma’lumotlari ishlatilmagan."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🎯 Loyihaning maqsadi")
        st.write(
            "Mijozning moliyaviy va shaxsiy ko‘rsatkichlari (oylik daromad, yosh, ish staji, "
            "mavjud qarz va so‘ralayotgan kredit summasi) asosida kredit ajratish imkoniyatini "
            "mashinali o‘qitish (**Decision Tree**) yordamida bashorat qilish va qaror sababini "
            "vizual daraxt ko‘rinishida tushuntirish."
        )

    with col2:
        st.markdown("### ⚙️ Ishlash tartibi")
        st.markdown(
            """
            1. **Ma’lumotlar:** Tayyor o‘quv bazasini ko‘ring yoki o‘z CSV faylingizni yuklang.
            2. **Tayyorlash:** Bo‘sh qiymatlarni to‘ldiring va ma’lumotlarni tekshiring.
            3. **O‘qitish:** *Decision Tree* modelini o‘qiting, metrikalar va daraxt grafigini ko‘ring.
            4. **Bashorat:** Yangi mijoz ma’lumotlarini kiritib, natija va izohni oling.
            5. **Hisobot:** Barcha bashorat natijalarini CSV formatida yuklab oling.
            """
        )

# ==========================================
# 2. MA'LUMOTLAR VA TAYYORLASH
# ==========================================
elif menu == "2. Ma’lumotlar va tayyorlash":
    st.title("📊 Ma’lumotlarni kiritish, ko‘rish va tayyorlash")

    source_option = st.radio(
        "Ma’lumot manbasini tanlang:",
        ["Tayyor sun’iy (sintetik) ma’lumotlar bazasi", "O‘zimning CSV faylimni yuklash"],
        horizontal=True,
    )

    if source_option == "Tayyor sun’iy (sintetik) ma’lumotlar bazasi":
        n_rows = st.slider("Yozuvlar sonini tanlang:", 100, 1000, 300, step=50)
        if st.button("🔄 Yangi sun’iy baza yaratish"):
            st.session_state.df = generate_synthetic_data(n_samples=n_rows)
            st.session_state.model = None
            st.success(f"{n_rows} ta yozuvdan iborat sun’iy ma’lumotlar bazasi yaratildi!")
    else:
        uploaded_file = st.file_uploader(
            "CSV fayl yuklang (ustunlar: daromad, yosh, ish_staji, mavjud_qarz, kredit_summasi, kredit_holati)",
            type=["csv"],
        )
        if uploaded_file is not None:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                required_cols = {"daromad", "yosh", "ish_staji", "mavjud_qarz", "kredit_summasi", "kredit_holati"}
                if not required_cols.issubset(set(uploaded_df.columns)):
                    st.error(f"Xatolik! CSV faylda quyidagi ustunlar bo‘lishi shart: {', '.join(required_cols)}")
                else:
                    st.session_state.df = uploaded_df
                    st.session_state.model = None
                    st.success("CSV fayl muvaffaqiyatli yuklandi!")
            except Exception as e:
                st.error(f"Faylni o‘qishda xatolik yuz berdi: {e}")

    df = st.session_state.df
    st.divider()

    c1, c2, c3 = st.columns(3)
    c1.metric("Jami yozuvlar soni", df.shape[0])
    c2.metric("Ustunlar soni", df.shape[1])
    c3.metric("Bo‘sh (NaN) qiymatlar", int(df.isnull().sum().sum()))

    st.subheader("📋 Ma’lumotlar jadvali (dastlabki 10 ta qator)")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("🔍 Ustun nomlari va ma’lumot turlari")
    info_df = pd.DataFrame({
        "Ustun nomi": df.columns,
        "Ma’lumot turi": df.dtypes.astype(str).values,
        "Bo‘sh qiymatlar soni": df.isnull().sum().values,
    })
    st.table(info_df)

    st.subheader("🧹 Ma’lumotlarni tayyorlash (bo‘sh qiymatlarni to‘ldirish)")
    fill_method = st.selectbox(
        "Bo‘sh qiymatlarni to‘ldirish usulini tanlang:",
        ["Median (o‘rtacha qiymat) bilan to‘ldirish", "Mean (o‘rta arifmetik) bilan to‘ldirish"],
    )

    if st.button("✅ Ma’lumotlarni tozalash va tayyorlash"):
        strategy = "median" if "Median" in fill_method else "mean"
        imputer = SimpleImputer(strategy=strategy)
        df_clean = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
        df_clean["kredit_holati"] = df_clean["kredit_holati"].round().astype(int)
        st.session_state.df = df_clean
        st.success(f"Barcha bo‘sh qiymatlar '{strategy}' usuli bilan muvaffaqiyatli to‘ldirildi!")
        st.rerun()

# ==========================================
# 3. MODELNI O'QITISH VA BAHOLASH
# ==========================================
elif menu == "3. Modelni o‘qitish va baholash":
    st.title("🧠 Decision Tree modelini o‘qitish va baholash")

    df = st.session_state.df.copy()
    if df.isnull().sum().sum() > 0:
        st.warning("⚠️ Ma’lumotlarda bo‘sh qiymatlar mavjud. Avval '2. Ma’lumotlar va tayyorlash' bo‘limida ularni tozalang yoki model avtomatik median bilan to‘ldiradi.")
        imputer = SimpleImputer(strategy="median")
        df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
        df["kredit_holati"] = df["kredit_holati"].round().astype(int)

    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        test_size = st.slider("Test (sinov) ma’lumotlari ulushi (%):", 10, 40, 20, step=5) / 100
    with col_p2:
        max_depth = st.slider("Daraxt chuqurligi (max_depth):", 2, 10, 4)
    with col_p3:
        criterion = st.selectbox("Bo‘linish mezoni (criterion):", ["gini", "entropy"])

    if st.button("🚀 Modelni o‘qitish (Train)", type="primary"):
        features = ["daromad", "yosh", "ish_staji", "mavjud_qarz", "kredit_summasi"]
        X = df[features]
        y = df["kredit_holati"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        clf = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        st.session_state.model = clf
        st.session_state.features = features
        st.session_state.metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "cm": confusion_matrix(y_test, y_pred),
            "train_count": len(X_train),
            "test_count": len(X_test),
        }
        st.success(
            f"Model muvaffaqiyatli o‘qitildi! (O‘qitish: {len(X_train)} ta, Sinov: {len(X_test)} ta yozuv)"
        )

    if st.session_state.metrics is not None:
        m = st.session_state.metrics
        st.divider()
        st.subheader("📈 Modelni baholash metrikalari (Test to‘plamida)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy (Aniqlik)", f"{m['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{m['precision']*100:.2f}%")
        m3.metric("Recall", f"{m['recall']*100:.2f}%")
        m4.metric("F1-Score", f"{m['f1']*100:.2f}%")

        g1, g2 = st.columns([1, 2])
        with g1:
            st.subheader("🔢 Chalkashlik matritsasi")
            fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
            disp = ConfusionMatrixDisplay(
                confusion_matrix=m["cm"], display_labels=["Rad etildi (0)", "Tasdiqlandi (1)"]
            )
            disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)
            st.pyplot(fig_cm)

        with g2:
            st.subheader("🌳 Omillar ahamiyati (Feature Importance)")
            importances = pd.Series(
                st.session_state.model.feature_importances_, index=st.session_state.features
            ).sort_values(ascending=True)
            fig_imp, ax_imp = plt.subplots(figsize=(6, 4))
            importances.plot(kind="barh", ax=ax_imp, color="#1f77b4")
            ax_imp.set_xlabel("Ta’sir darajasi (ulushi)")
            ax_imp.set_title("Qarorga eng ko‘p ta’sir qiluvchi belgilar")
            st.pyplot(fig_imp)

        st.subheader("🌲 Qarorlar daraxti (Decision Tree) strukturasi")
        fig_tree, ax_tree = plt.subplots(figsize=(18, 8))
        plot_tree(
            st.session_state.model,
            feature_names=st.session_state.features,
            class_names=["Rad etildi", "Tasdiqlandi"],
            filled=True,
            rounded=True,
            fontsize=9,
            ax=ax_tree,
        )
        st.pyplot(fig_tree)

# ==========================================
# 4. BASHORAT VA NATIJANI IZOHLASH
# ==========================================
elif menu == "4. Bashorat va natijani izohlash":
    st.title("🔮 Yangi mijoz uchun kredit bashorati")

    if st.session_state.model is None:
        st.warning("⚠️ Avval '3. Modelni o‘qitish va baholash' bo‘limiga o‘tib, modelni o‘qiting!")
    else:
        with st.form("prediction_form"):
            st.subheader("Mijoz ma’lumotlarini kiriting:")
            c1, c2 = st.columns(2)
            with c1:
                mijoz_ismi = st.text_input("Mijoz F.I.Sh. (shartli ism):", value="Aliyev Vali")
                daromad = st.number_input("Oylik daromad (so‘m):", min_value=0, value=12_000_000, step=500_000)
                yosh = st.number_input("Yoshi:", min_value=16, max_value=90, value=32, step=1)
            with c2:
                ish_staji = st.number_input("Ish staji (yil):", min_value=0, max_value=60, value=5, step=1)
                mavjud_qarz = st.number_input("Mavjud oylik qarz to‘lovi (so‘m):", min_value=0, value=1_500_000, step=250_000)
                kredit_summasi = st.number_input("So‘ralayotgan kredit summasi (so‘m):", min_value=0, value=40_000_000, step=1_000_000)

            submitted = st.form_submit_button("💡 Kredit imkoniyatini hisoblash")

        if submitted:
            if not mijoz_ismi.strip():
                st.error("❌ Xatolik: Iltimos, mijoz ismini kiriting!")
            elif daromad <= 0:
                st.error("❌ Xatolik: Oylik daromad 0 dan katta bo‘lishi shart!")
            elif kredit_summasi <= 0:
                st.error("❌ Xatolik: So‘ralayotgan kredit summasi 0 dan katta bo‘lishi kerak!")
            elif ish_staji > (yosh - 16):
                st.error("❌ Xatolik: Ish staji mijozning yoshiga mos kelmayapti (mantiqiy xato)!")
            else:
                input_data = pd.DataFrame([{
                    "daromad": daromad,
                    "yosh": yosh,
                    "ish_staji": ish_staji,
                    "mavjud_qarz": mavjud_qarz,
                    "kredit_summasi": kredit_summasi,
                }])

                model = st.session_state.model
                pred = model.predict(input_data)[0]
                proba = model.predict_proba(input_data)[0]

                st.divider()
                if pred == 1:
                    st.success(
                        f"✅ **Natija: KREDIT OLISH IMKONIYATI YUQORI (Tasdiqlandi)** — Ehtimollik: **{proba[1]*100:.1f}%**"
                    )
                else:
                    st.error(
                        f"🚫 **Natija: KREDIT RAD ETILISHI EHTIMOLI YUQORI** — Rad etilish ehtimoli: **{proba[0]*100:.1f}%**"
                    )

                st.subheader("📝 Qaror qanday qabul qilindi? (Model izohi)")
                oylik_tolov = kredit_summasi / 24
                qarz_yuki = ((mavjud_qarz + oylik_tolov) / daromad) * 100

                top_feature = st.session_state.features[np.argmax(model.feature_importances_)]
                st.write(f"- **Modeldagi eng muhim belgi:** `{top_feature}`")
                st.write(f"- **Hisoblangan taxminiy qarz yuki (24 oyga):** oylik daromadning **{qarz_yuki:.1f}%** qismi (me’yor: < 55%).")
                st.write(f"- **Ish staji va yosh ko‘rsatkichi:** {yosh} yosh, {ish_staji} yillik tajriba.")

                st.session_state.history.append({
                    "Mijoz": mijoz_ismi,
                    "Daromad": daromad,
                    "Yosh": yosh,
                    "Ish staji": ish_staji,
                    "Mavjud qarz": mavjud_qarz,
                    "Kredit summasi": kredit_summasi,
                    "Natija": "Tasdiqlandi" if pred == 1 else "Rad etildi",
                    "Ishonchlilik (%)": round(max(proba) * 100, 1),
                })

# ==========================================
# 5. HISOBOT (CSV YUKLAB OLISH)
# ==========================================
elif menu == "5. Hisobot (CSV yuklab olish)":
    st.title("📥 Hisobot va natijalarni eksport qilish")

    if len(st.session_state.history) == 0:
        st.info("Hozircha bashoratlar tarixi bo‘sh. Avval '4. Bashorat va natijani izohlash' bo‘limida kamida bitta hisoblash bajaring.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.subheader("📋 Bajarilgan bashoratlar jadvali")
        st.dataframe(hist_df, use_container_width=True)

        csv_bytes = hist_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Natijalarni CSV formatida yuklab olish",
            data=csv_bytes,
            file_name="kredit_bashorat_hisoboti.csv",
            mime="text/csv",
            type="primary",
        )
