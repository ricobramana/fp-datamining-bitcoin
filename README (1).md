# FP Data Mining - Prediksi Arah Harga Bitcoin (Decision Tree)

File di folder ini:
- app.py                 : aplikasi Streamlit (EDA + hasil model)
- requirements.txt       : daftar library untuk deploy
- data_siap_model.csv    : data setelah Data Preparation (fitur + target)
- hasil_prediksi_uji.csv : prediksi model pada data uji
- metrik_evaluasi.csv    : accuracy/precision/recall/F1 latih dan uji
- feature_importance.csv : impurity & permutation importance

Jalankan lokal: pip install -r requirements.txt && streamlit run app.py
