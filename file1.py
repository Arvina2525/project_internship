#Task1
# Required packages:
# pip install pandas matplotlib

import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files


# --- Load your dataset ---
# Option A: load local CSV
# df = pd.read_csv('path/to/your/file.csv')

# Option B: load from GitHub raw CSV (example)
# df = pd.read_csv('https://raw.githubusercontent.com/Prodigy-InfoTech/data-science-datasets/main/Task%201/yourfile.csv')

# For demo I create a small sample dataset — replace this with your df above
import numpy as np
np.random.seed(42)
df = pd.DataFrame({
    'Gender': np.random.choice(['Male','Female','Other'], size=300, p=[0.48,0.48,0.04]),
    'Age': np.clip(np.random.normal(loc=30, scale=8, size=300).astype(int), 18, 65)
})

# --- 1) Bar chart for a categorical column (e.g., Gender) ---
counts = df['Gender'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8,5))
ax.bar(counts.index, counts.values)          # do not set colors unless you want custom styling
ax.set_title('Distribution of Gender')
ax.set_xlabel('Gender')
ax.set_ylabel('Count')
fig.tight_layout()
fig.savefig('gender_bar_chart.png', dpi=200)  # saved to working dir
plt.show()
files.download('gender_bar_chart.png')

# --- 2) Histogram for a continuous column (e.g., Age) ---
fig, ax = plt.subplots(figsize=(8,5))
ax.hist(df['Age'], bins=10)                  # choose bins as needed
ax.set_title('Distribution of Age')
ax.set_xlabel('Age')
ax.set_ylabel('Frequency')
fig.tight_layout()
fig.savefig('age_histogram.png', dpi=200)
plt.show()