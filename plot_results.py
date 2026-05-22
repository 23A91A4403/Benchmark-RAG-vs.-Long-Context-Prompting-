import json
import matplotlib.pyplot as plt
import numpy as np

# Load the analysis results
try:
    with open("results/position_sensitivity_analysis.json", "r") as f:
        data = json.load(f)
except FileNotFoundError:
    print("Error: position_sensitivity_analysis.json not found. Run evaluate.py first.")
    exit(1)

# Extract data
categories = ['Beginning (0-25%)', 'Middle (25-75%)', 'End (75-100%)']
rag_scores = [
    data["rag"]["beginning_25_percent"]["bert_score_f1"],
    data["rag"]["middle_50_percent"]["bert_score_f1"],
    data["rag"]["end_25_percent"]["bert_score_f1"]
]
lc_scores = [
    data["long_context"]["beginning_25_percent"]["bert_score_f1"],
    data["long_context"]["middle_50_percent"]["bert_score_f1"],
    data["long_context"]["end_25_percent"]["bert_score_f1"]
]

# Set style for a modern, premium look
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

# Bar settings
bar_width = 0.35
index = np.arange(len(categories))

# Modern colors: Slate Blue for RAG, Deep Terracotta/Coral for Long-Context
color_rag = '#2b5c8f'
color_lc = '#e06666'

# Plot bars
rects1 = ax.bar(index - bar_width/2, rag_scores, bar_width, label='RAG (FAISS + MiniLM)', color=color_rag, alpha=0.9, edgecolor='none')
rects2 = ax.bar(index + bar_width/2, lc_scores, bar_width, label='Long-Context (Truncated 6K)', color=color_lc, alpha=0.9, edgecolor='none')

# Add text labels on top of bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='semibold')

autolabel(rects1)
autolabel(rects2)

# Labels and Styling
ax.set_xlabel('Reference Answer Position in Source Document', fontsize=11, fontweight='bold', labelpad=12, color='#333333')
ax.set_ylabel('Average BERTScore F1', fontsize=11, fontweight='bold', labelpad=12, color='#333333')
ax.set_title('Answer Quality vs. Information Location (Lost in the Middle Test)', fontsize=14, fontweight='bold', pad=20, color='#111111')
ax.set_xticks(index)
ax.set_xticklabels(categories, fontsize=10, fontweight='semibold', color='#444444')
ax.set_ylim(0, 1.1)  # Extra space for labels on top

# Legend styling
ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#e2e2e2', framealpha=0.95, fontsize=10)

# Add minor grid lines for premium touch
ax.yaxis.grid(True, linestyle='--', alpha=0.6, color='#cccccc')
ax.xaxis.grid(False)

# Remove top and right spines
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['left'].set_color('#cccccc')
ax.spines['bottom'].set_color('#cccccc')

# Adjust layout and save
plt.tight_layout()
plt.savefig('results/position_sensitivity_chart.png', dpi=300, bbox_inches='tight')
print("Position sensitivity chart successfully saved to results/position_sensitivity_chart.png")
