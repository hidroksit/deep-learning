import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class CustomMLP:
    """
    Özel Çok Katmanlı Algılayıcı (MLP) Sınıfı.
    İkili sınıflandırma (Binary Classification) için tasarlanmıştır.
    """
    def __init__(self, input_size, hidden_size, output_size=1, learning_rate=0.01, epochs=1000):
        # Hiperparametreler ve başlangıç ayarları
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        
        # Ağırlıkların ilklendirilmesi (Başlangıç ağırlıkları)
        np.random.seed(42)
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * 0.01
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * 0.01
        self.b2 = np.zeros((1, self.output_size))

    # Private Metotlar
    def __sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def __sigmoid_derivative(self, z):
        s = self.__sigmoid(z)
        return s * (1 - s)

    def __binary_cross_entropy_loss(self, y_true, y_pred):
        m = y_true.shape[0]
        # Log(0) hatasını önlemek için epsilon eklenir
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = - (1/m) * np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss

    # Public Metotlar
    def fit(self, X, y, X_val=None, y_val=None):
        """Modeli SGD (Stochastic Gradient Descent) mantığı ile tam batch üzerinden eğitir."""
        m = X.shape[0]
        y = y.reshape(-1, 1)
        if y_val is not None:
            y_val = y_val.reshape(-1, 1)

        for epoch in range(self.epochs):
            # İleri Yayılım (Forward Propagation)
            Z1 = np.dot(X, self.W1) + self.b1
            A1 = self.__sigmoid(Z1)
            Z2 = np.dot(A1, self.W2) + self.b2
            A2 = self.__sigmoid(Z2)

            # Geri Yayılım (Backward Propagation)
            dZ2 = A2 - y
            dW2 = (1/m) * np.dot(A1.T, dZ2)
            db2 = (1/m) * np.sum(dZ2, axis=0, keepdims=True)

            dZ1 = np.dot(dZ2, self.W2.T) * self.__sigmoid_derivative(Z1)
            dW1 = (1/m) * np.dot(X.T, dZ1)
            db1 = (1/m) * np.sum(dZ1, axis=0, keepdims=True)

            # Ağırlık Güncelleme (SGD - Optimizasyon)
            self.W1 -= self.learning_rate * dW1
            self.b1 -= self.learning_rate * db1
            self.W2 -= self.learning_rate * dW2
            self.b2 -= self.learning_rate * db2

    def predict(self, X):
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = self.__sigmoid(Z1)
        Z2 = np.dot(A1, self.W2) + self.b2
        A2 = self.__sigmoid(Z2)
        return (A2 >= 0.5).astype(int)

# --- Veri Yükleme ve Ön İşleme ---
data = load_breast_cancer()
X, y = data.data, data.target

# Eğitim, Validasyon (Dev) ve Test setlerine ayırma
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42) # 0.25 x 0.8 = 0.2

# Standardizasyon (Veri Ön İşleme)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# --- 1. Model: Laboratuvardaki 2 Katmanlı (1 Gizli Katmanlı) Model ---
print("--- Custom MLP (1 Gizli Katman, 16 Nöron) ---")
custom_model = CustomMLP(input_size=X_train_scaled.shape[1], hidden_size=16, learning_rate=0.1, epochs=1000)
custom_model.fit(X_train_scaled, y_train, X_val_scaled, y_val)

custom_train_preds = custom_model.predict(X_train_scaled)
custom_test_preds = custom_model.predict(X_test_scaled)

print(f"Eğitim Doğruluğu: {accuracy_score(y_train, custom_train_preds):.4f}")
print(f"Test Doğruluğu: {accuracy_score(y_test, custom_test_preds):.4f}")
print(f"Test Recall: {recall_score(y_test, custom_test_preds):.4f}")
print("Karmaşıklık Matrisi (Test):\n", confusion_matrix(y_test, custom_test_preds))

# --- 2. Model: Scikit-Learn ile Aynı Mimarinin Tekrar Yazılması ---
print("\n--- Scikit-Learn MLPClassifier (Karşılaştırma) ---")
# Aynı hiperparametreler, SGD optimizasyonu ve başlangıç ayarları
sklearn_model = MLPClassifier(hidden_layer_sizes=(16,), activation='logistic', solver='sgd', 
                              learning_rate_init=0.1, max_iter=1000, random_state=42)
sklearn_model.fit(X_train_scaled, y_train)

sklearn_test_preds = sklearn_model.predict(X_test_scaled)

print(f"Eğitim Doğruluğu: {sklearn_model.score(X_train_scaled, y_train):.4f}")
print(f"Test Doğruluğu: {accuracy_score(y_test, sklearn_test_preds):.4f}")
print(f"Test Recall: {recall_score(y_test, sklearn_test_preds):.4f}")
print("Karmaşıklık Matrisi (Test):\n", confusion_matrix(y_test, sklearn_test_preds))
