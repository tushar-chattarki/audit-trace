"""
run.py  — Master runner for the Audit-Trace project
===================================================

Usage:
    python run.py                   # Starts FastAPI backend (port 8000) & Streamlit UI (port 8501)
    python run.py --dash            # Starts Dash dashboard instead of Streamlit
    python run.py --api-only        # Starts FastAPI backend only
    python run.py --ui-only         # Starts Streamlit UI only
    python run.py --retrain         # Re-runs dataset engineering & XGBoost training
"""

import sys
import os
import subprocess
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

def run_cmd(cmd, check=True):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(BASE_DIR))
    if check and res.returncode != 0:
        sys.exit(res.returncode)

def main():
    parser = argparse.ArgumentParser(description="Audit-Trace Master Runner")
    parser.add_argument("--retrain", action="store_true", help="Force rebuild of dataset and retrain model")
    parser.add_argument("--api-only", action="store_true", help="Start only FastAPI backend")
    parser.add_argument("--ui-only", action="store_true", help="Start only Streamlit dashboard")
    parser.add_argument("--dash", action="store_true", help="Launch Plotly Dash instead of Streamlit")
    args = parser.parse_args()

    # Step 1: Verify data and model
    dataset_exists = (BASE_DIR / "data" / "fraud_dataset.csv").exists()
    model_exists = (BASE_DIR / "data" / "xgb_fraud_model.pkl").exists()
    eval_datasets_exist = (BASE_DIR / "data" / "datasets" / "mixed_fraud_scenarios.csv").exists()

    if not eval_datasets_exist:
        print("\n=======================================================")
        print("STAGE 0: Generating 5 reproducible evaluation datasets")
        print("=======================================================")
        run_cmd([sys.executable, str(BASE_DIR / "scripts" / "generate_datasets.py")])

    if args.retrain or not dataset_exists:
        print("\n=======================================================")
        print("STAGE 1: Building feature-engineered dataset from PaySim")
        print("=======================================================")
        run_cmd([sys.executable, str(BASE_DIR / "scripts" / "build_dataset.py")])

    if args.retrain or not model_exists:
        print("\n=======================================================")
        print("STAGE 2: Training XGBoost anomaly & fraud classifier")
        print("=======================================================")
        run_cmd([sys.executable, str(BASE_DIR / "scripts" / "train_model.py")])

    processes = []

    # Step 2: Start API backend
    if not args.ui_only:
        print("\n=======================================================")
        print("STAGE 3: Starting FastAPI Backend on http://localhost:8000")
        print("Swagger Docs at: http://localhost:8000/docs")
        print("=======================================================")
        p_api = subprocess.Popen([
            sys.executable, "-m", "uvicorn",
            "api.detection_agent:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload"
        ], cwd=str(BASE_DIR))
        processes.append(p_api)

    # Step 3: Start UI Frontend
    if not args.api_only:
        if args.dash:
            print("\n=======================================================")
            print("STAGE 4: Starting Dash Dashboard on http://localhost:8050")
            print("=======================================================")
            p_ui = subprocess.Popen([
                sys.executable, str(BASE_DIR / "dashboard" / "dashboard.py")
            ], cwd=str(BASE_DIR))
            processes.append(p_ui)
        else:
            print("\n=======================================================")
            print("STAGE 4: Starting Streamlit Compliance UI on http://localhost:8501")
            print("=======================================================")
            p_ui = subprocess.Popen([
                sys.executable, "-m", "streamlit", "run",
                str(BASE_DIR / "dashboard" / "app_streamlit.py"),
                "--server.port", "8501",
                "--server.headless", "true"
            ], cwd=str(BASE_DIR))
            processes.append(p_ui)

    print("\n✅ All Audit-Trace services are running.")
    print("   • API Swagger Docs: http://localhost:8000/docs")
    print("   • Reviewer UI:     http://localhost:8501 (or Dash on 8050)")
    print("\nPress Ctrl+C to terminate all services.")

    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping services...")
        for p in processes:
            p.terminate()

if __name__ == "__main__":
    main()
