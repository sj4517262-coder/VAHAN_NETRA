"""
Generate professional evaluation graphs.
Run: python plot_results.py
"""
import matplotlib.pyplot as plt
import numpy as np

# ---- Your evaluation numbers ----
metrics = {
    "Plate\nAccuracy": (27.3, 45.5),
    "Character\nAccuracy": (70.1, 80.4),
    "Format\nRate": (45.5, 63.6),
}
cer_before, cer_after = 29.9, 19.6

# Character confusions (from your output)
confusions = {
    "M→K": 1, "J→I": 1, "2→9": 1, "0→C": 1,
    "3→5": 1, "K→S": 1, "L→O": 1, "3→0": 1,
}

# ===== FIGURE 1: Before vs After =====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

labels = list(metrics.keys())
before = [v[0] for v in metrics.values()]
after = [v[1] for v in metrics.values()]
x = np.arange(len(labels))
w = 0.35

b1 = ax1.bar(x - w/2, before, w, label="Before Optimization", color="#f87171")
b2 = ax1.bar(x + w/2, after, w, label="After Optimization", color="#4ade80")
ax1.set_ylabel("Accuracy (%)", fontsize=12)
ax1.set_title("Recognition Accuracy: Before vs After Optimization",
              fontsize=13, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.legend()
ax1.set_ylim(0, 100)
ax1.grid(axis="y", alpha=0.3)
for bars in (b1, b2):
    for bar in bars:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}%", ha="center", fontsize=9)

# CER comparison
ax2.bar(["Before", "After"], [cer_before, cer_after],
        color=["#f87171", "#4ade80"], width=0.5)
ax2.set_ylabel("Character Error Rate (%)", fontsize=12)
ax2.set_title("Character Error Rate (Lower = Better)",
              fontsize=13, fontweight="bold")
ax2.grid(axis="y", alpha=0.3)
for i, v in enumerate([cer_before, cer_after]):
    ax2.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig("eval_data/accuracy_comparison.png", dpi=150, bbox_inches="tight")
print("Saved: eval_data/accuracy_comparison.png")

# ===== FIGURE 2: Character Confusions =====
fig2, ax3 = plt.subplots(figsize=(10, 5))
keys = list(confusions.keys())
vals = list(confusions.values())
ax3.barh(keys, vals, color="#38bdf8")
ax3.set_xlabel("Number of Occurrences", fontsize=12)
ax3.set_title("Most Common Character Confusions (Truth → Predicted)",
              fontsize=13, fontweight="bold")
ax3.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("eval_data/confusions.png", dpi=150, bbox_inches="tight")
print("Saved: eval_data/confusions.png")

# ===== FIGURE 3: Overall Summary Pie =====
fig3, ax4 = plt.subplots(figsize=(7, 7))
perfect = 5
one_err = 4
multi_err = 2
ax4.pie([perfect, one_err, multi_err],
        labels=[f"Perfect\n({perfect})",
                f"1-char error\n({one_err})",
                f"Multi-char error\n({multi_err})"],
        colors=["#4ade80", "#fbbf24", "#f87171"],
        autopct="%1.0f%%", startangle=90,
        textprops={"fontsize": 11})
ax4.set_title("Recognition Quality Breakdown (11 plates)",
              fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("eval_data/quality_pie.png", dpi=150, bbox_inches="tight")
print("Saved: eval_data/quality_pie.png")

plt.show()