import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

cm = np.array([
    [178, 0,   0,   5,   0,   0,   0,   0],
    [0,   225, 0,   0,   0,   0,   0,   0],
    [0,   1,   213, 6,   3,   0,   1,   1],
    [4,   1,   3,   191, 3,   12,  11,  0],
    [0,   0,   3,   3,   173, 2,   1,   0],
    [1,   1,   0,   35,  3,   171, 2,   0],
    [1,   0,   2,   1,   0,   0,   221, 0],
    [0,   0,   0,   0,   0,   0,   0,   225]
])

class_names = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "ig",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet"
]

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - CNN 1")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()