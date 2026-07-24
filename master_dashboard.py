import streamlit as st
import requests
import pandas as pd
from PIL import Image
import os

# --- إعدادات الصفحة الأساسية ---
st.set_page_config(page_title="Sales Forecasting Platform", page_icon="", layout="wide")

# --- القائمة الجانبية (Sidebar) للربط بين الـ Milestones ---
st.sidebar.title(" مراحل المشروع (Milestones)")
page = st.sidebar.radio("اختر المرحلة:", 
    [" الصفحة الرئيسية", 
     " Milestone 1 & 2: استكشاف البيانات", 
     " Milestone 3: تقييم النموذج", 
     " Milestone 4: واجهة التنبؤ (Live API)"]
)

st.sidebar.markdown("---")
st.sidebar.info("تم تطوير هذا النظام للتنبؤ بالمبيعات باستخدام XGBoost ومعمارية MLOps متكاملة.")

# ---------------------------------------------------------
# الصفحة الرئيسية
# ---------------------------------------------------------
if page == " الصفحة الرئيسية":
    st.title(" منصة التنبؤ بالمبيعات والطلب")
    st.markdown("""
    مرحباً بك في النظام المتكامل للتنبؤ بالمبيعات. 
    هذا المشروع يغطي دورة حياة البيانات بالكامل (End-to-End Data Science Lifecycle):
    * **Milestone 1 & 2:** تنظيف البيانات، استخراج الميزات الزمنية، وتحليل العوامل الخارجية.
    * **Milestone 3:** بناء وتدريب نموذج XGBoost وتحسين معلماته.
    * **Milestone 4:** نشر النموذج عبر FastAPI وربطه بواجهة مستخدم تفاعلية.
    
     **استخدم القائمة الجانبية للتنقل بين أجزاء المشروع.**
    """)

# ---------------------------------------------------------
# صفحة Milestone 1 & 2 (EDA & Advanced Analysis)
# ---------------------------------------------------------
elif page == " Milestone 1 & 2: استكشاف البيانات":
    st.title(" استكشاف البيانات والتحليل المتقدم")
    st.write("ملخص لأهم الرؤى (Insights) المستخرجة من تحليل 58 مليون سجل مبيعات.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("اتجاه المبيعات الشهري (Seasonality)")
        if os.path.exists("monthly_sales_trend_final.png"):
            st.image(Image.open("monthly_sales_trend_final.png"), use_column_width=True)
        else:
            st.warning("صورة اتجاه المبيعات غير موجودة. يرجى تشغيل ملف milestone1_eda.ipynb")
            
        st.subheader("تأثير أيام الدعم الغذائي (SNAP)")
        if os.path.exists("snap_impact_final.png"):
            st.image(Image.open("snap_impact_final.png"), use_column_width=True)

    with col2:
        st.subheader("مبيعات فئات المنتجات")
        if os.path.exists("category_sales_final.png"):
            st.image(Image.open("category_sales_final.png"), use_column_width=True)
            
        st.subheader("خريطة الارتباط (Correlation)")
        if os.path.exists("correlation_heatmap_final.png"):
            st.image(Image.open("correlation_heatmap_final.png"), use_column_width=True)

# ---------------------------------------------------------
# صفحة Milestone 3 (Model Evaluation)
# ---------------------------------------------------------
elif page == " Milestone 3: تقييم النموذج":
    st.title(" تقييم أداء نموذج XGBoost")
    st.markdown("""
    تم تدريب النموذج النهائي ومقارنته مع نماذج متعددة. أثبتت النتائج استقرار النموذج وقدرته على التنبؤ بدقة عالية.
    """)
    
    # عرض مقاييس الأداء (يمكنك تحديث هذه الأرقام بناءً على آخر رن لـ fast_evaluation.py)
    col1, col2, col3 = st.columns(3)
    col1.metric("R-squared", "0.7647")
    col2.metric("RMSE", "1.7481")
    col3.metric("MAE", "0.6428")
    
    st.markdown("---")
    st.subheader("تحليل البواقي (Residual Plot)")
    if os.path.exists("residual_plot.png"):
        st.image(Image.open("residual_plot.png"), caption="تمركز الأخطاء حول الصفر يثبت عدم تحيز النموذج", width=700)
    else:
        st.warning("صورة التقييم غير موجودة. يرجى تشغيل ملف fast_evaluation.py")

# ---------------------------------------------------------
# صفحة Milestone 4 (Live Prediction)
# ---------------------------------------------------------
elif page == " Milestone 4: واجهة التنبؤ (Live API)":
    st.title(" التنبؤ اللحظي بالمبيعات")
    st.write("أدخل بيانات المنتج للحصول على توقعات المبيعات عبر الـ API.")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            store_id = st.text_input("Store ID (رقم المتجر)", value="STORE_1")
            item_category = st.text_input("Item Category (فئة المنتج)", value="FOODS")
            lag_7 = st.number_input("Lag 7 (مبيعات نفس اليوم الأسبوع الماضي)", value=10.0)
            
        with col2:
            rolling_mean_7 = st.number_input("Rolling Mean 7 (متوسط آخر 7 أيام)", value=12.5)
            wday = st.selectbox("Day of Week (يوم الأسبوع 1-7)", options=[1, 2, 3, 4, 5, 6, 7])
            snap = st.selectbox("SNAP (يوم دعم غذائي؟)", options=[0, 1])
            
        submitted = st.form_submit_button("توقع المبيعات (Predict Sales)")
        
    if submitted:
        api_url = "http://127.0.0.1:8000/predict"
        payload = {
            "store_id": store_id,
            "item_category": item_category,
            "lag_7": lag_7,
            "rolling_mean_7": rolling_mean_7,
            "wday": wday,
            "snap": snap,
            # تعبئة باقي الميزات الافتراضية للـ API
            "wm_yr_wk": 11601, "year": 2016, "month": 1, "day": 1, "lag_1": 0.0,
            "item_subcategory": 1, "item_number": 1, "sell_price": 5.0, "price_flag": 0,
            "is_weekend": 0, "snap_weekend": 0, "wday_x_snap": 0,
            "is_event": 0, "event_count": 0, "event_impact": 0.0
        }
        
        try:
            with st.spinner("جاري الاتصال بالـ API..."):
                response = requests.post(api_url, json={"features": payload})
            if response.status_code == 200:
                result = response.json()
                st.success(f"المبيعات المتوقعة: **{result['predicted_sales']:.2f}** وحدة")
            else:
                st.error(f"خطأ في الـ API: {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("لم يتم العثور على السيرفر! تأكد من تشغيل ملف main.py أولاً (uvicorn main:app --reload)")