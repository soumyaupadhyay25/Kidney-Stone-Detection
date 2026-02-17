import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt

# ======== Metrics from Test Results ========
accuracy = 0.9986
precision = 1.00
recall = 1.00
f1_score = 1.00

# ===============================
# 1️⃣ Accuracy Line Graph
# ===============================
plt.figure()
plt.plot([1], [accuracy], marker='o')
plt.xticks([1], ["Test Accuracy"])
plt.ylim(0.95, 1.01)
plt.grid(True)
plt.title("Model Accuracy")
plt.ylabel("Score")
plt.show()

# ===============================
# 2️⃣ F1 Score Line Graph
# ===============================
plt.figure()
plt.plot([1], [f1_score], marker='o')
plt.xticks([1], ["F1 Score"])
plt.ylim(0.95, 1.01)
plt.grid(True)
plt.title("Model F1 Score")
plt.ylabel("Score")
plt.show()

# ===============================
# 3️⃣ Combined Performance Graph
# ===============================
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
values = [accuracy, precision, recall, f1_score]

plt.figure()
plt.plot(metrics, values, marker='o')
plt.ylim(0.95, 1.01)
plt.grid(True)
plt.title("Overall Model Performance")
plt.ylabel("Score")
plt.show()
