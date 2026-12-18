# ocean pH from where the salts can form (Tosi et al. 2023, supp table 4)

import os
import matplotlib.pyplot as plt

base = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(base, "plots")
os.makedirs(outdir, exist_ok=True)

salts = {
    "NH4Cl\n(ammonium chloride)": (0, 11),
    "NaHCO3\n(sodium bicarbonate)": (6, 11),
    "(NH4)2CO3\n(ammonium carbonate)": (9.5, 10.5),
}

# overlap
low = max(r[0] for r in salts.values())
high = min(r[1] for r in salts.values())
print(f"all three at pH {low} to {high}")

plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(10, 4.5))
colors = ["magenta", "yellow", "cyan"]
for i, (name, (a, b)) in enumerate(salts.items()):
    ax.barh(i, b - a, left=a, height=0.5, color=colors[i], alpha=0.8)
ax.axvspan(low, high, color="white", alpha=0.25, label=f"all three: pH {low}-{high}")
ax.axvline(7, color="gray", ls="--")
ax.text(7.1, 2.55, "neutral (7)", color="gray")
ax.axvline(8.1, color="lime", ls="--")
ax.text(8.2, 2.55, "Earth's ocean (8.1)", color="lime")
ax.set_yticks(range(len(salts)))
ax.set_yticklabels(salts.keys())
ax.set_xlim(4, 14)
ax.set_ylim(-0.5, 2.8)
ax.set_xlabel("pH", fontweight="bold")
ax.set_title("What pH was Ganymede's ocean?", fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "ocean_ph_simple.png"), dpi=150)
plt.show()
