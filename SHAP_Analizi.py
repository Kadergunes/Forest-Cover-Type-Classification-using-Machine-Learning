import joblib
import shap
import matplotlib.pyplot as plt

paket = joblib.load("final_model.joblib")
model = paket["model"]
s = paket["scaler"]
sutunlar = paket["sutunlar"]
X_test = paket["X_test"]

X_test_scaled = s.transform(X_test[sutunlar])
X_sample = X_test_scaled.sample(n=300, random_state=42)

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_sample)

shap_list = [shap_values.values[:, :, i] for i in range(shap_values.values.shape[2])]
shap.summary_plot(shap_list, X_sample, plot_type="bar", max_display=10,
class_names=[f"Cover_Type {i}" for i in range(1, 8)], show=False)
plt.title("SHAP Genel Özellik Önemi (Tüm Sınıflar)")
plt.tight_layout()
plt.show()

sinif_idx = 1
shap.plots.beeswarm(shap_values[:, :, sinif_idx], max_display=10, show=False)
plt.title(f"SHAP Beeswarm - Cover_Type {sinif_idx + 1}")
plt.tight_layout()
plt.show()

ornek_idx = 0
shap.plots.waterfall(shap_values[ornek_idx, :, sinif_idx], max_display=10, show=False)
plt.tight_layout()
plt.show() 
