
from pathlib import Path
import sys
import joblib
import traceback

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def inspect_model_files():

    print("=" * 65)
    print("OPTIMAL PRICE PREDICTION - MODEL INSPECTION")
    print("=" * 65)

    print(f"\nProject Root: {PROJECT_ROOT}")

    # ========================================================
    # 2. VALIDATE PROJECT DIRECTORY
    # ========================================================

    try:
        if not PROJECT_ROOT.exists():
            raise FileNotFoundError(
                f"Project directory does not exist: {PROJECT_ROOT}"
            )

        if not PROJECT_ROOT.is_dir():
            raise NotADirectoryError(
                f"Project path is not a directory: {PROJECT_ROOT}"
            )

    except (FileNotFoundError, NotADirectoryError) as error:
        print(f"\nDIRECTORY ERROR: {error}")
        return

    except PermissionError as error:
        print(f"\nPERMISSION ERROR: {error}")
        return

    # ========================================================
    # 3. FIND JOBLIB FILES
    # ========================================================

    try:
        model_files = list(PROJECT_ROOT.rglob("*.joblib"))

        if not model_files:
            raise FileNotFoundError(
                "No .joblib model files found in the project."
            )

        print("\nMODEL FILES FOUND:", len(model_files))

    except PermissionError as error:
        print(f"\nSEARCH PERMISSION ERROR: {error}")
        return

    except OSError as error:
        print(f"\nFILE SEARCH ERROR: {error}")
        return

    # ========================================================
    # 4. INSPECT EACH MODEL
    # ========================================================

    for index, file_path in enumerate(model_files, start=1):

        print("\n" + "-" * 65)
        print(f"MODEL {index}")
        print("-" * 65)

        print("File:", file_path.relative_to(PROJECT_ROOT))

        try:
            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Model file not found: {file_path}"
                )

            model = joblib.load(file_path)

            print("Loading Status: SUCCESS")
            print("Object Type:", type(model).__name__)

            # Check pipeline
            if hasattr(model, "steps"):

                print("\nPipeline detected.")

                for step_name, step_object in model.steps:
                    print(
                        f"{step_name}: "
                        f"{type(step_object).__name__}"
                    )

            # Check named steps
            elif hasattr(model, "named_steps"):

                print("\nPipeline steps:")
                print(list(model.named_steps.keys()))

            # Check model parameters
            if hasattr(model, "get_params"):

                print("\nModel Parameters:")

                parameters = model.get_params()

                for parameter, value in parameters.items():
                    print(f"{parameter}: {value}")

            # Check Decision Tree
            model_name = type(model).__name__

            if model_name == "DecisionTreeRegressor":
                print("\nCONFIRMED: Decision Tree Regressor")

            elif model_name == "Pipeline":
                print("\nPipeline detected. Inspect its steps above.")

            else:
                print("\nNote: This object is not directly identified "
                      "as a DecisionTreeRegressor.")

        except FileNotFoundError as error:
            print("FILE ERROR:", error)

        except PermissionError as error:
            print("PERMISSION ERROR:", error)

        except EOFError as error:
            print("INCOMPLETE MODEL FILE:", error)

        except (ValueError, TypeError, ImportError, ModuleNotFoundError) as error:
            print("MODEL LOADING ERROR:", error)

        except Exception as error:
            print("UNEXPECTED ERROR:", error)
            traceback.print_exc()

    print("\n" + "=" * 65)
    print("MODEL INSPECTION COMPLETED")
    print("=" * 65)


# ============================================================
# 5. EXECUTION
# ============================================================

if __name__ == "__main__":

    try:
        inspect_model_files()

    except KeyboardInterrupt:
        print("\nInspection interrupted by user.")

    except Exception as error:
        print("\nAPPLICATION ERROR:", error)
        traceback.print_exc()
