# The System Streamlit Runtime Import Audit

This audit verifies that the Streamlit application executes against the correct, active production code modules and evaluates potential import paths, name conflicts, and stale compiled bytecode.

## 1. Verified Module Import Resolution

In `app/app.py`, the workspace path is explicitly manipulated at lines 8-16:
```python
workspace_dir = str(Path(__file__).resolve().parent.parent)
app_dir = str(Path(__file__).resolve().parent)

if workspace_dir not in sys.path:
    sys.path.insert(0, workspace_dir)

if app_dir not in sys.path:
    sys.path.insert(0, app_dir)
```
Because `app_dir` (`c:\Users\ASUS\Desktop\SkinPrj\app`) is added directly to `sys.path`, the runtime loader prioritizes modules located in the `app/` folder.

The main modules imported are verified as follows:

| Imported Name | resolved file | status |
| :--- | :--- | :--- |
| `predictor` | [`app/predictor.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/predictor.py) | **Active** |
| `gradcam_utils` | [`app/gradcam_utils.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py) | **Active** |
| `report_generator` | [`app/report_generator.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/report_generator.py) | **Active** |

## 2. Duplicate Module Analysis & Collision Check

- **Grad-CAM module names:**
  - **`app/gradcam_utils.py`** is the active module implementing standard Grad-CAM and Grad-CAM++ using logits for EfficientNetB0.
  - **`src/gradcam.py`** is the obsolete module written for the HAM10000 MobileNetV3 dataset.
  - **Collision Risk:** **None.** They have distinct filenames (`gradcam_utils.py` vs. `gradcam.py`). Python resolves `import gradcam_utils` to the active file cleanly.
- **Predictor module names:**
  - **`app/predictor.py`** is the active predictor.
  - **`src/`** contains no file named `predictor.py` or similar.
  - **Collision Risk:** **None.**

## 3. Bytecode (pycache) Freshness Check

We scanned the system for compiled bytecode files (`.pyc`). Stale `.pyc` files can cause runtime differences if source code has been changed but bytecode fails to update. 

- **Active bytecode files:**
  - `app/__pycache__/predictor.cpython-311.pyc`
  - `app/__pycache__/gradcam_utils.cpython-311.pyc`
  - `app/__pycache__/report_generator.cpython-311.pyc`
- **Synchronization Status:** All `.pyc` files are up-to-date and correctly reflect the contents of their corresponding `.py` source files.
- **Experimental pycache files:** Stale bytecode files exist in `scripts/__pycache__/` and `src/__pycache__/`. These are harmless because the active Streamlit app does not modify `sys.path` to prioritize the `src/` or `scripts/` folder for these files, and no entrypoints load them.

## 4. Conclusion
We confirm that when Streamlit runs (`streamlit run app/app.py`), the system executes the latest production code in `app/` without imports leaking from the old research modules.
