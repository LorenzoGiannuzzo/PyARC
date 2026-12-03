# Import necessary libraries
import argparse
import os
import sys

#Lorenzo Giannuzzo: the legacy modules use paths relative to this folder, so the working
# directory is set here and PyARC can be launched from any folder
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LAUNCH_DIR = os.getcwd()
os.chdir(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from PyARC import PyARC
import pyarc_v2


# Class to manage the legacy PyARC models
class ModelManager:

    def __init__(self):
        # Initialize PyARC instance
        self.pyarc_instance = PyARC()

    # Method to use a pre-trained model
    def use_pretrained_model(self):
        # Reconstruct profiles using the pre-trained model
        self.pyarc_instance.reconstruct_profiles()

    # Method to train a new model
    def train_new_model(self):
        # Set paths for input training data
        data_file_path = os.path.join(SCRIPT_DIR, "..", "data", "Input Training Data", "train_data.csv")
        tou_file_path = os.path.join(SCRIPT_DIR, "..", "data", "Input Training Data", "train_tou.csv")

        # Train a new model using PyARC
        self.pyarc_instance.train_model(data_file_path, tou_file_path)

    # Method to use a user-trained model
    def use_user_trained_model(self):
        # Use the user-trained model
        self.pyarc_instance.user_trained_model()


DONE_RECONSTRUCTION = (" ~ Output Data generated are located in the '...\\data\\Output Data' folder.\n"
                       " ~ Output Plots are located in the '...\\plots' folder.\n\nThanks for using PyARC!")


def run_legacy(option):
    model_manager = ModelManager()
    if option == "pretrained":
        model_manager.use_pretrained_model()
        print("\n---------------------------------------------------\n"
              "Pre-trained model successfully used to reconstruct profiles.\n\n" + DONE_RECONSTRUCTION)
    elif option == "train":
        model_manager.train_new_model()
        print("\n---------------------------------------------------\nNew model successfully trained.\n\n"
              " ~ Your new trained model is located in the '...\\User-trained Model' folder.\n\n"
              "Thanks for using PyARC!")
    elif option == "user":
        model_manager.use_user_trained_model()
        print("\n---------------------------------------------------\n"
              "User-trained model successfully used to reconstruct profiles.\n\n" + DONE_RECONSTRUCTION)


def run_v2_train(mode, **paths):
    pyarc_v2.train(mode=mode, **paths)
    print("\n---------------------------------------------------\nNew v2 model successfully trained.\n\n"
          " ~ The model is located in the '...\\User-trained Model v2' folder (or in the chosen model folder).\n"
          " ~ Output Plots are located in the '...\\plots' folder (or in the chosen plots folder).\n\n"
          "Thanks for using PyARC!")


def run_v2_reconstruct(**paths):
    pyarc_v2.reconstruct(**paths)
    print("\n---------------------------------------------------\n"
          "Profiles successfully reconstructed with the v2 model.\n\n" + DONE_RECONSTRUCTION)


# Function to start the interactive program
def start_program():
    print("\n---------------------------------------------------\nWelcome to PyARC! What would you like to do?\n")
    print(" Legacy method (as published):")
    print(" 1. Reconstruct Residential Aggregate Electrical Load Profiles using the pre-trained model")
    print(" 2. Train a new model")
    print(" 3. Reconstruct Residential Aggregate Electrical Load Profiles using the user-trained model")
    print("\n v2 method:")
    print(" 4. Train a new v2 model")
    print(" 5. Reconstruct Residential Electrical Load Profiles using the v2 user-trained model")
    print(" 6. Reconstruct Residential Electrical Load Profiles using the v2 pre-trained model "
          "(Italian residential users, ARERA F1/F2/F3 bands)")

    # Get user input for the desired action
    choice = input("\nEnter the number corresponding to the desired action: ").strip()

    # Execute the chosen action
    if choice in ("1", "2", "3"):
        run_legacy({"1": "pretrained", "2": "train", "3": "user"}[choice])
    elif choice == "4":
        mode = input("\nModel type: 1 = shape regression (recommended, default), "
                     "2 = clustering with soft assignment: ").strip()
        run_v2_train("clustering" if mode == "2" else "regression")
    elif choice == "5":
        run_v2_reconstruct()
    elif choice == "6":
        run_v2_reconstruct(model_dir=pyarc_v2.PRETRAINED_MODEL_DIR)
    else:
        print("\n---------------------------------------------------\nInvalid choice. Please enter a valid number.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="PyARC: reconstruction of residential hourly load profiles from monthly ToU bills. "
                    "Run without arguments for the interactive menu.")
    sub = parser.add_subparsers(dest="command")

    p_train = sub.add_parser("train", help="Train a v2 model")
    p_train.add_argument("--mode", choices=["regression", "clustering"], default="regression")
    p_train.add_argument("--train-dir", default=pyarc_v2.DEFAULT_TRAIN_DIR,
                         help="Folder with train_data.csv(.gz), train_tou.csv and optional train_info.csv")
    p_train.add_argument("--model-dir", default=pyarc_v2.DEFAULT_MODEL_DIR)
    p_train.add_argument("--plots-dir", default=pyarc_v2.DEFAULT_PLOTS_DIR)
    p_train.add_argument("--holidays", default=pyarc_v2.DEFAULT_HOLIDAYS, help="Optional CSV with a Date column")
    p_train.add_argument("--n-estimators", type=int, default=100, help="Number of trees (default 100)")
    p_train.add_argument("--min-samples-leaf", type=int, default=20,
                         help="Minimum number of monthly profiles in a leaf (default 20); smaller values give "
                              "slightly lower errors and much larger model files")

    p_rec = sub.add_parser("reconstruct", help="Reconstruct profiles with a v2 model")
    p_rec.add_argument("--input-dir", default=pyarc_v2.DEFAULT_INPUT_DIR, help="Folder with data.csv and tou.csv")
    p_rec.add_argument("--model-dir", default=pyarc_v2.DEFAULT_MODEL_DIR,
                       help="Folder of the v2 model to use (e.g., a model shared by another user)")
    p_rec.add_argument("--pretrained", action="store_true",
                       help="Use the pre-trained v2 model for Italian residential users")
    p_rec.add_argument("--output-dir", default=pyarc_v2.DEFAULT_OUTPUT_DIR)
    p_rec.add_argument("--plots-dir", default=pyarc_v2.DEFAULT_PLOTS_DIR)
    p_rec.add_argument("--holidays", default=pyarc_v2.DEFAULT_HOLIDAYS, help="Optional CSV with a Date column")

    p_leg = sub.add_parser("legacy", help="Run the legacy (published) method")
    p_leg.add_argument("option", choices=["pretrained", "train", "user"])
    return parser


def _abs(path):
    #Lorenzo Giannuzzo: relative paths given on the command line refer to the folder PyARC
    # was launched from, not to the folder of this script
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(LAUNCH_DIR, path))


# Entry point for the script
if __name__ == "__main__":
    if len(sys.argv) == 1:
        start_program()
    else:
        args = build_parser().parse_args()
        if args.command == "train":
            run_v2_train(args.mode, train_dir=_abs(args.train_dir),
                         model_dir=_abs(args.model_dir), plots_dir=_abs(args.plots_dir),
                         holidays_path=_abs(args.holidays), n_estimators=args.n_estimators,
                         min_samples_leaf=args.min_samples_leaf)
        elif args.command == "reconstruct":
            model_dir = pyarc_v2.PRETRAINED_MODEL_DIR if args.pretrained else _abs(args.model_dir)
            run_v2_reconstruct(input_dir=_abs(args.input_dir), model_dir=model_dir,
                               output_dir=_abs(args.output_dir),
                               plots_dir=_abs(args.plots_dir),
                               holidays_path=_abs(args.holidays))
        elif args.command == "legacy":
            run_legacy(args.option)
        else:
            build_parser().print_help()
