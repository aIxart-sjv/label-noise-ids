import pandas as pd
import matplotlib.pyplot as plt
import os


# ======================================================
# CONFIGURATION
# ======================================================

# Path to your results file
RESULT_FILE = "../model_comparison_results.csv"

# Output folder (current folder)
OUTPUT_DIR = "./"

# Create folder if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ======================================================
# LOAD RESULTS
# ======================================================

print("Loading results file...")

df = pd.read_csv(RESULT_FILE)

# Convert noise rate to percentage
df["noise_percent"] = df["noise_rate"] * 100

print("Results loaded successfully.")


# ======================================================
# PLOT FUNCTION
# ======================================================

def generate_plot(metric, title, filename):

    plt.figure(figsize=(8, 6))

    # Plot each model
    for model_name in df["model"].unique():

        model_data = df[df["model"] == model_name]

        plt.plot(
            model_data["noise_percent"],
            model_data[metric],
            marker="o",
            linewidth=2,
            markersize=6,
            label=model_name
        )

    plt.xlabel("Noise Level (%)", fontsize=12)
    plt.ylabel(metric.replace("_", " ").upper(), fontsize=12)
    plt.title(title, fontsize=14)

    plt.legend()
    plt.grid(True)

    # Save figure
    save_path = os.path.join(OUTPUT_DIR, filename)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.close()

    print(f"Saved: {filename}")


# ======================================================
# GENERATE PLOTS
# ======================================================

generate_plot(
    metric="accuracy",
    title="Model Accuracy vs Label Noise Level",
    filename="accuracy_vs_noise.png"
)

generate_plot(
    metric="f1_macro",
    title="Macro F1 Score vs Label Noise Level",
    filename="f1_vs_noise.png"
)


print("\nAll plots generated successfully.")
print("Location: results/plots/")