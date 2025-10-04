import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# =====================================================
# 1. Import dataset Diabetes
# =====================================================
dataset = pd.read_csv("Dataset of Diabetes .csv")

print("📌 Dataset Awal:")
print(dataset.head(), "\n")

# =====================================================
# 2. Pisahkan fitur (X) dan label (Y)
#    - Buang kolom ID & No_Pation karena bukan fitur
#    - Label = kolom CLASS
# =====================================================
X = dataset.drop(columns=["ID", "No_Pation", "CLASS"])
Y = dataset["CLASS"]

# =====================================================
# 3. Tangani Missing Value hanya untuk kolom numerik
# =====================================================
num_cols = X.select_dtypes(include=[np.number]).columns
imp_mean = SimpleImputer(strategy='mean')
X[num_cols] = imp_mean.fit_transform(X[num_cols])

# =====================================================
# 4. Encoding kolom kategorikal
# =====================================================
# Encode Gender (M/F → 0/1)
le_gender = LabelEncoder()
X["Gender"] = le_gender.fit_transform(X["Gender"])

# Encode CLASS (N/P → 0/1)
le_class = LabelEncoder()
Y = le_class.fit_transform(Y)

print("📌 Setelah Encoding:")
print(X.head(), "\n")
print("📌 Label (Y):", np.unique(Y), "\n")

# =====================================================
# 5. Split Dataset (Train - Test)
# =====================================================
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=1
)

print("📌 Jumlah data Train:", len(X_train))
print("📌 Jumlah data Test :", len(X_test), "\n")

# =====================================================
# 6. Feature Scaling (hanya numerik)
# =====================================================
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

print("📌 X_train setelah Scaling:")
print(X_train[:5], "\n")
print("📌 X_test setelah Scaling:")
print(X_test[:5], "\n")

print("✅ Preprocessing selesai tanpa error!")
