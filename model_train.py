import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
data_dict = pickle.load(open('./data.pickle', 'rb'))
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# Check if dataset is not empty
if len(data) == 0 or len(labels) == 0:
    raise ValueError("Dataset is empty. Please check if 'data.pickle' contains valid data.")

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# Train classifier with recommended parameters
model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
model.fit(x_train, y_train)

# Evaluate
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)
print(f'{score * 100:.2f}% of samples were classified correctly!')

# Save model
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

# Plot confusion matrix
cm = confusion_matrix(y_test, y_predict, labels=np.unique(labels))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=np.unique(labels), yticklabels=np.unique(labels), cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()
