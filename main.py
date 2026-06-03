"""
=============================================================
  Predictive Modeling Using Machine Learning
  main.py — Run the full ML pipeline in one command
=============================================================
  Usage: python main.py
"""

import sys, os, subprocess

def run(script, label):
    print(f"\n{'='*55}\n  ▶  {label}\n{'='*55}")
    r = subprocess.run([sys.executable, script])
    if r.returncode != 0:
        print(f"❌ Failed: {label}")
        sys.exit(1)

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print("\n🚀 Starting ML Pipeline: Employee Attrition Prediction\n")
    run("scripts/preprocess.py",        "Step 1 — Data Preprocessing")
    run("scripts/train_models.py",      "Step 2 — Model Training & Evaluation")
    run("scripts/visualize_results.py", "Step 3 — Visualizations")
    print("\n🎉 PIPELINE COMPLETE!")
    print("📁 Outputs saved in 'outputs/' folder:")
    print("   • chart1_confusion_matrices.png")
    print("   • chart2_roc_curves.png")
    print("   • chart3_feature_importance.png")
    print("   • chart4_model_comparison.png")
    print("   • chart5_dt_depth_vs_accuracy.png\n")
