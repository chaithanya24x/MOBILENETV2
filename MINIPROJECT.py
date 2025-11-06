# ===================== IMPORTS =====================
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.utils.multiclass import unique_labels
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, confusion_matrix, accuracy_score

# ===================== LOAD DATA =====================
dataset = pd.read_csv("dataset.csv")
dataset['TimeTag'] = pd.to_datetime(dataset['TimeTag'], format='%Y/%m/%d %H:%M')

# Extract time features
dataset['Month'] = dataset['TimeTag'].dt.month
dataset['Hour'] = dataset['TimeTag'].dt.hour
dataset['Minute'] = dataset['TimeTag'].dt.minute
dataset['Day'] = dataset['TimeTag'].dt.day
dataset['Year'] = dataset['TimeTag'].dt.year
dataset['Second'] = dataset['TimeTag'].dt.second

dataset.drop(columns=['TimeTag'], inplace=True)
dataset.drop_duplicates(inplace=True)

# ===================== LABEL ENCODING =====================
le = LabelEncoder()
dataset['Label'] = le.fit_transform(dataset['Label'])
labels = le.classes_

# ===================== FEATURE SPLIT =====================
y = dataset['Label']
x = dataset.drop('Label', axis=1)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# ===================== METRIC FUNCTION =====================
precision, recall, fscore, accuracy = [], [], [], []

def calculateMetrics(algorithm, predict, testY):
    testY = testY.astype('int')
    predict = predict.astype('int')

    p = precision_score(testY, predict, average='macro') * 100
    r = recall_score(testY, predict, average='macro') * 100
    f = f1_score(testY, predict, average='macro') * 100
    a = accuracy_score(testY, predict) * 100

    precision.append(p)
    recall.append(r)
    fscore.append(f)
    accuracy.append(a)

    print(f"\n{algorithm} Metrics:")
    print(f"Accuracy  : {a:.2f}")
    print(f"Precision : {p:.2f}")
    print(f"Recall    : {r:.2f}")
    print(f"F1 Score  : {f:.2f}")

    # Auto-select actual label names present in prediction/test set
    all_labels = unique_labels(testY, predict)
    label_names = [labels[i] for i in all_labels]

    print(f"\n{algorithm} Classification Report:\n")
    print(classification_report(testY, predict, target_names=label_names))

    # Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion_matrix(testY, predict), annot=True, fmt="g",
                xticklabels=label_names, yticklabels=label_names, cmap="Blues")
    plt.title(f"{algorithm} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

# ===================== KNN CLASSIFIER =====================
if os.path.exists('KNeighborsClassifier.pkl'):
    knn = joblib.load('KNeighborsClassifier.pkl')
    print('KNN model loaded successfully.')
else:
    knn = KNeighborsClassifier()
    knn.fit(x_train, y_train)
    joblib.dump(knn, 'KNeighborsClassifier.pkl')
    print('KNN model trained and saved.')

predict = knn.predict(x_test)
calculateMetrics("KNeighborsClassifier", predict, y_test)

# ===================== EXTRA TREES CLASSIFIER =====================
if os.path.exists('ExtraTrees_model.pkl'):
    ex = joblib.load('ExtraTrees_model.pkl')
    print('Extra Trees model loaded successfully.')
else:
    ex = ExtraTreesClassifier()
    ex.fit(x_train, y_train)
    joblib.dump(ex, 'ExtraTrees_model.pkl')
    print('Extra Trees model trained and saved.')

predict = ex.predict(x_test)
calculateMetrics("ExtraTreesClassifier", predict, y_test)

# ===================== COMPARE MODELS =====================
algorithm_names = ["KNN Classifier", "Extra Trees Classifier"]
values = [[algorithm_names[i], precision[i], recall[i], fscore[i], accuracy[i]] for i in range(len(algorithm_names))]

performance_df = pd.DataFrame(values, columns=["Algorithm", "Precision", "Recall", "FScore", "Accuracy"])
print("\nModel Comparison:")
print(performance_df)

# ===================== PREDICTIONS ON NEW TEST DATA =====================
test = pd.read_csv("test.csv")
test['TimeTag'] = pd.to_datetime(test['TimeTag'], format='%Y/%m/%d %H:%M')

test['Month'] = test['TimeTag'].dt.month
test['Hour'] = test['TimeTag'].dt.hour
test['Minute'] = test['TimeTag'].dt.minute
test['Day'] = test['TimeTag'].dt.day
test['Year'] = test['TimeTag'].dt.year
test['Second'] = test['TimeTag'].dt.second

test.drop(columns=['TimeTag'], inplace=True)
if 'Label' in test.columns:
    test.drop(columns=['Label'], inplace=True)

# Predict and interpret results
predictions = ex.predict(test)
test['Prediction'] = predictions

label_map = {
    0: 'Core Broken Level 1',
    1: 'Insufficient Lubrication Level 2',
    2: 'Cavity Block Level 1',
    3: 'Cavity Block Level 2',
    4: 'Cavity Block Level 3',
    5: 'Core Broken Level 2',
    6: 'Core Broken Level 3',
    7: 'Normal',
    8: 'Insufficient Lubrication Level 1'
}

print("\nPredictions on Test Data:")
for i, p in enumerate(predictions):
    print(test.iloc[i])
    print(f"Row {i}: ************************************************** {label_map[p]}")