import pandas as pd
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

# Load training data only
train_df = pd.read_csv('Training_realistic.csv')

# checking data
print("=" * 50)
print("DATA CHECK")
print("=" * 50)
print(f"Training data shape: {train_df.shape}")
print(f"Number of unique diseases: {train_df.iloc[:, -1].nunique()}")

# Check disease distribution
disease_counts = train_df.iloc[:, -1].value_counts()
print(f"\nDisease distribution:")
print(f"Minimum samples per disease: {disease_counts.min()}")
print(f"Maximum samples per disease: {disease_counts.max()}")
print(f"Average samples per disease: {disease_counts.mean():.1f}")

# Show the 5 least common diseases
print(f"\n5 Least common diseases:")
for disease, count in disease_counts.nsmallest(5).items():
    print(f"  {disease}: {count} samples")

print("\n" + "=" * 50)
print("PREPARING TRAIN/VALIDATION/TEST SPLITS")
print("=" * 50)

X = train_df.iloc[:, :-1]
y = train_df.iloc[:, -1]

# Split into train+validation (80%) and test (20%)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y
)

# Split train+validation into train (80% of 80% = 64%) and validation (20% of 80% = 16%)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,  # 0.25 * 0.8 = 0.2 of original data
    random_state=42,
    stratify=y_train_val
)

print(f"Original data: {X.shape}")
print(f"Training set (64%): {X_train.shape}")
print(f"Validation set (16%): {X_val.shape}")
print(f"Test set (20%): {X_test.shape}")

# Save symptom names
symptom_names = X_train.columns.tolist()
joblib.dump(symptom_names, "symptom_names.pkl")
print(f"\nSaved {len(symptom_names)} symptom names")

# Train the model
print("\n" + "=" * 50)
print("TRAINING MODEL")
print("=" * 50)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'  # Helps with imbalanced classes
)

print("Training model...")
model.fit(X_train, y_train)

# Evaluate on validation set
print("\n" + "=" * 50)
print("VALIDATION RESULTS")
print("=" * 50)

val_pred = model.predict(X_val)
val_acc = accuracy_score(y_val, val_pred)

print(f"Validation Accuracy: {val_acc:.4f}")
print("\nValidation Classification Report:")
print(classification_report(y_val, val_pred, zero_division=0))

# Evaluate on test set (FINAL EVALUATION)
print("\n" + "=" * 50)
print("TEST RESULTS (FINAL EVALUATION)")
print("=" * 50)

test_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, test_pred)

print(f"Test Accuracy: {test_acc:.4f}")
print("\nTest Classification Report:")
print(classification_report(y_test, test_pred, zero_division=0))

# Cross-validation for more reliable evaluation
print("\n" + "=" * 50)
print("CROSS-VALIDATION RESULTS")
print("=" * 50)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train_val, y_train_val, cv=cv, scoring='accuracy')

print(f"Cross-validation scores: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Feature importance
print("\n" + "=" * 50)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 50)

importances = model.feature_importances_
feature_importance = pd.DataFrame({
    'symptom': symptom_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print("\nTop 20 Most Important Symptoms:")
print(feature_importance.head(20).to_string(index=False))

# Save model
joblib.dump(model, 'disease_model.pkl')
print(f"\nModel saved: disease_model.pkl")

# Save disease labels (from all training data)
disease_labels = sorted(y.unique().tolist())
joblib.dump(disease_labels, 'disease_labels.pkl')
print(f"Saved {len(disease_labels)} disease labels")

# Model diagnostics
print("\n" + "=" * 50)
print("MODEL DIAGNOSTICS")
print("=" * 50)

# Check for any symptoms that are never used (all zeros)
zero_importance = feature_importance[feature_importance['importance'] == 0]
print(f"Symptoms with zero importance: {len(zero_importance)}")

if len(zero_importance) > 0:
    print("\nSymptoms with zero importance (can potentially be removed):")
    print(zero_importance['symptom'].tolist())

# Check model confidence on test set
probs = model.predict_proba(X_test)
max_probs = np.max(probs, axis=1)
print(f"\nConfidence on test set:")
print(f"Average confidence: {max_probs.mean():.4f}")
print(f"Minimum confidence: {max_probs.min():.4f}")
print(f"Maximum confidence: {max_probs.max():.4f}")

# Check if any predictions are uncertain (confidence < 0.5)
uncertain_predictions = sum(max_probs < 0.5)
print(f"Uncertain predictions (confidence < 0.5): {uncertain_predictions}/{len(max_probs)}")

# Train final model on all data (train + validation + test) for deployment
print("\n" + "=" * 50)
print("FINAL MODEL FOR DEPLOYMENT")
print("=" * 50)

final_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)

print("Training final model on ALL data...")
final_model.fit(X, y)  # Train on 100% of data

# Save final model
joblib.dump(final_model, 'disease_model_final.pkl')
print(f"Final model saved: disease_model_final.pkl")
print("Use this model for production/deployment")

print("\n" + "=" * 50)
print("TRAINING COMPLETE!")
print("=" * 50)
print("\nSUMMARY:")
print(f"- Training samples: {X_train.shape[0]}")
print(f"- Validation samples: {X_val.shape[0]}")
print(f"- Test samples: {X_test.shape[0]}")
print(f"- Validation accuracy: {val_acc:.4f}")
print(f"- Test accuracy: {test_acc:.4f}")
print(f"- Cross-validation accuracy: {cv_scores.mean():.4f}")
print(f"- Number of diseases: {len(disease_labels)}")
print(f"- Number of symptoms: {len(symptom_names)}")