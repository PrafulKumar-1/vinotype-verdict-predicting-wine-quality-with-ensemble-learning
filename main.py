import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import classification_report, accuracy_score

# Generate synthetic wine quality data
np.random.seed(42)
n_samples = 100
data = {
    'fixed acidity': np.random.rand(n_samples) * 10,
    'volatile acidity': np.random.rand(n_samples) * 2,
    'citric acid': np.random.rand(n_samples) * 1,
    'residual sugar': np.random.rand(n_samples) * 6,
    'chlorides': np.random.rand(n_samples) * 0.5,
    'free sulfur dioxide': np.random.rand(n_samples) * 70,
    'total sulfur dioxide': np.random.rand(n_samples) * 300,
    'density': 0.98 + np.random.rand(n_samples) * 0.05,
    'pH': 3 + np.random.rand(n_samples) * 1,
    'sulphates': np.random.rand(n_samples) * 2,
    'alcohol': 8 + np.random.rand(n_samples) * 6,
    'quality': np.random.randint(3, 9, n_samples)  # Quality scores between 3 and 8
}
df = pd.DataFrame(data)

# Define features (X) and target (y)
X = df.drop('quality', axis=1)
y = df['quality']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Initialize ensemble models
rf_model = RandomForestClassifier(random_state=42)
gb_model = GradientBoostingClassifier(random_state=42)
ada_model = AdaBoostClassifier(random_state=42)

# Train the models
rf_model.fit(X_train, y_train)
gb_model.fit(X_train, y_train)
ada_model.fit(X_train, y_train)

# Make predictions
rf_predictions = rf_model.predict(X_test)
gb_predictions = gb_model.predict(X_test)
ada_predictions = ada_model.predict(X_test)

# Evaluate the models
print("Random Forest Classifier:")
print(classification_report(y_test, rf_predictions))
print("Accuracy:", accuracy_score(y_test, rf_predictions))

print("\nGradient Boosting Classifier:")
print(classification_report(y_test, gb_predictions))
print("Accuracy:", accuracy_score(y_test, gb_predictions))

print("\nAdaBoost Classifier:")
print(classification_report(y_test, ada_predictions))
print("Accuracy:", accuracy_score(y_test, ada_predictions))