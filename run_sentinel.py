
import subprocess
import sys

def run_module(module_name):
    subprocess.run([sys.executable, "-m", module_name], check=True)

def main():

    while True:

        print("\n================================")
        print("       SENTINEL AI SYSTEM")
        print(" AI-Based Fraud and Risk Detection")
        print("================================")

        print("\n1. Data Preprocessing")
        print("2. Fraud Detection")
        print("3. Risk Analysis")
        print("4. Machine Learning Training")
        print("5. New Transaction Prediction")
        print("6. Generate Visual Reports")
        print("7. What-If Fraud Simulator")
        print("0. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":
            run_module("src.data_preprocessing")

        elif choice == "2":
            run_module("src.fraud_detection")

        elif choice == "3":
            run_module("src.risk_analysis")

        elif choice == "4":
            run_module("src.machine_learning")

        elif choice == "5":
            run_module("main")

        elif choice == "6":
            run_module("src.visual_reports")

        elif choice == "7":
            run_module("src.what_if_simulator")        

        elif choice == "0":
            print("\nThank you for using Sentinel AI!")
            break

        else:
            print("\nInvalid choice. Please try again.")


if __name__ == "__main__":
    main()
