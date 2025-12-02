# import streamlit as st
# import pandas as pd
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.linear_model import LogisticRegression
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.tree import DecisionTreeClassifier

# # -------------------------
# # عنوان برنامه
# # -------------------------
# st.title("Car Sorting 🚗✨")
# st.write("تحلیل سرعت و قدرت ابرماشین‌ها + تست مدل‌های ML")

# # -------------------------
# # آپلود یا خواندن فایل
# # -------------------------
# uploaded_file = st.file_uploader("فایل supercars_combined_large.csv را آپلود کن", type=["csv"])

# if uploaded_file:
#     cars = pd.read_csv(uploaded_file)
#     st.subheader("🔹 داده‌ها")
#     st.dataframe(cars.head())

#     # آماده‌سازی داده
#     X = cars[['Top Speed (km/h)']]
#     y = cars['Horsepower']

#     # تقسیم دیتاست
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

#     # نرمال‌سازی
#     scaler = MinMaxScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)

#     # -------------------------
#     # نمودار سرعت vs قدرت
#     # -------------------------
#     st.subheader("📈 نمودار سرعت در برابر قدرت")
#     fig, ax = plt.subplots()
#     ax.scatter(X, y)
#     ax.set_xlabel("Top Speed (km/h)")
#     ax.set_ylabel("Horsepower")
#     ax.set_title("Speed vs Power")
#     st.pyplot(fig)

#     # -------------------------
#     # انتخاب مدل
#     # -------------------------
#     st.subheader("🤖 انتخاب مدل Machine Learning")

#     model_choice = st.selectbox(
#         "مدل مورد نظر را انتخاب کن:",
#         ["Logistic Regression", "Decision Tree", "KNN"]
#     )

#     if model_choice == "Logistic Regression":
#         model = LogisticRegression()
#     elif model_choice == "Decision Tree":
#         model = DecisionTreeClassifier()
#     else:
#         model = KNeighborsClassifier()

#     # -------------------------
#     # آموزش مدل
#     # -------------------------
#     model.fit(X_train_scaled, y_train)
#     score = model.score(X_train_scaled, y_train)*100

#     st.success(f"✔️ مدل آموزش داده شد! \n\n **دقت مدل: {score:.2f}**")

# else:
#     st.warning("لطفاً فایل CSV را آپلود کن.")



import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# -------------------------
#  Custom CSS (Pink + Sparkly Glass)
# -------------------------
page_bg = """
<style>
body {
    background: linear-gradient(135deg, #ffc0cb, #ffe6f0, #fff0f5);
    background-attachment: fixed;
    font-family: 'Comic Sans MS', cursive, sans-serif;
}

.big-title {
    color: #ff1493;
    text-shadow: 0 0 10px #ff69b4, 0 0 20px #ff1493, 0 0 30px #ffb6c1;
    font-size: 50px;
    font-weight: 900;
    text-align: center;
    animation: glow 2s infinite alternate;
}

@keyframes glow {
    from { text-shadow: 0 0 5px #ff69b4, 0 0 10px #ff1493, 0 0 15px #ffb6c1; }
    to { text-shadow: 0 0 20px #ff69b4, 0 0 30px #ff1493, 0 0 40px #ffb6c1; }
}

.glass-box {
    padding: 25px;
    border-radius: 20px;
    background: rgba(255, 182, 193, 0.35);
    backdrop-filter: blur(12px);
    border: 2px solid rgba(255, 105, 180, 0.5);
    box-shadow: 0 8px 25px rgba(255, 20, 147, 0.3);
    margin-bottom: 30px;
    transition: transform 0.3s, box-shadow 0.3s;
}

.glass-box:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 35px rgba(255, 20, 147, 0.5);
}

.stButton>button {
    background: linear-gradient(135deg, #ff69b4, #ff1493);
    color: white;
    font-weight: bold;
    border-radius: 15px;
    padding: 10px 25px;
    box-shadow: 0 5px 15px rgba(255, 105, 180, 0.4);
    transition: all 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 8px 20px rgba(255, 20, 147, 0.6);
}
</style>
"""

st.markdown(page_bg, unsafe_allow_html=True)

# -------------------------
# عنوان
# -------------------------
st.markdown("<h1 class='big-title'>🚗 Car Sorting — ML Analyzer ✨</h1>", unsafe_allow_html=True)
st.write("یک برنامه شیک و خوشگل برای تحلیل سرعت و قدرت ابرماشین‌ها + تست مدل‌های مختلف ML ❤️‍🔥")

# -------------------------
# فایل دیتاست
# -------------------------
st.markdown("<div class='glass-box'>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("📂 فایل supercars_combined_large.csv را آپلود کن", type=["csv"])
st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file:
    cars = pd.read_csv(uploaded_file)

    # --- Glass: Data Preview ---
    st.markdown("<div class='glass-box'>", unsafe_allow_html=True)
    st.subheader("🔹 داده‌های اولیه")
    st.dataframe(cars.head())
    st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------
    # Features
    # -------------------------
    X = cars[['Top Speed (km/h)']]
    y = cars['Horsepower']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # -------------------------
    # نمودار
    # -------------------------
    st.markdown("<div class='glass-box'>", unsafe_allow_html=True)
    st.subheader("📈 نمودار سرعت vs قدرت")

    fig, ax = plt.subplots()
    # استفاده از ستون به صورت Series برای رنگ
    scatter = ax.scatter(X['Top Speed (km/h)'], y, c=X['Top Speed (km/h)'], cmap='pink_r', s=100, edgecolors='white', alpha=0.8)
    ax.set_xlabel("Top Speed (km/h)")
    ax.set_ylabel("Horsepower")
    ax.set_title("Speed vs Power", color='#ff1493')
    plt.grid(True, linestyle='--', alpha=0.3)
    st.pyplot(fig)
    st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------
    # انتخاب مدل
    # -------------------------
    st.markdown("<div class='glass-box'>", unsafe_allow_html=True)
    st.subheader("🤖 انتخاب مدل")

    model_choice = st.selectbox(
        "مدل موردنظر را انتخاب کن:",
        ["Logistic Regression", "Decision Tree", "KNN"]
    )

    if model_choice == "Logistic Regression":
        model = LogisticRegression()
    elif model_choice == "Decision Tree":
        model = DecisionTreeClassifier()
    else:
        model = KNeighborsClassifier()

    model.fit(X_train_scaled, y_train)
    score = model.score(X_train_scaled, y_train)

    st.success(f"✔️ دقت مدل: **{score:.2f}**")
    st.markdown("</div>", unsafe_allow_html=True)

else:
    st.warning("فایل را آپلود کن رزی! 🩷")
