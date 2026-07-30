"""
verify_env.py
Run this after installing requirements to confirm the environment is correct.
Usage: python verify_env.py
"""

import sys

REQUIRED = [
    ("torch",        "2.2.0",  "torch.__version__"),
    ("numpy",        "1.26.0", "numpy.__version__"),
    ("pandas",       "2.2.0",  "pandas.__version__"),
    ("sklearn",      "1.4.0",  "sklearn.__version__"),
    ("tqdm",         "4.66.0", "tqdm.__version__"),
    ("matplotlib",   "3.8.0",  "matplotlib.__version__"),
    ("seaborn",      "0.13.0", "seaborn.__version__"),
    ("joblib",       "1.3.0",  "joblib.__version__"),
]

def version_ok(installed: str, minimum: str) -> bool:
    from packaging.version import Version
    return Version(installed) >= Version(minimum)


def main():
    print("=" * 55)
    print("  DRL Traffic Detection — Environment Verification")
    print("=" * 55)

    # Check packaging is available for version comparison
    try:
        from packaging.version import Version  # noqa: F401
    except ImportError:
        print("[WARN] 'packaging' not installed. Installing now...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "packaging", "-q"])
        from packaging.version import Version  # noqa: F401

    all_ok = True
    for pkg_import, min_ver, version_attr in REQUIRED:
        try:
            mod = __import__(pkg_import)
            # Resolve nested attribute (e.g., "sklearn.__version__")
            attr_parts = version_attr.split(".")
            val = mod
            for part in attr_parts[1:]:
                val = getattr(val, part)
            installed = str(val)
            ok = version_ok(installed, min_ver)
            status = "OK" if ok else "UPGRADE NEEDED"
            print(f"  {'[OK]' if ok else '[!!]'} {pkg_import:<14} {installed:<12} (min {min_ver})  {'' if ok else status}")
            if not ok:
                all_ok = False
        except ImportError:
            print(f"  [XX] {pkg_import:<14} NOT INSTALLED")
            all_ok = False

    # PyTorch-specific: check CPU threading
    print()
    try:
        import torch
        n_threads = torch.get_num_threads()
        print(f"  PyTorch CPU threads available : {n_threads}")
        print(f"  A3CAD requires                : 12 (matches i7-8700 thread count)")
        if n_threads < 12:
            print(f"  [WARN] Only {n_threads} threads detected. Check if running on target hardware.")
        else:
            print(f"  [OK] Thread count is sufficient for 12-agent A3CAD setup.")
    except Exception as e:
        print(f"  [!!] Could not check PyTorch threads: {e}")

    # Python version check
    print()
    py = sys.version_info
    py_str = f"{py.major}.{py.minor}.{py.micro}"
    py_ok = py.major == 3 and py.minor >= 10
    print(f"  {'[OK]' if py_ok else '[!!]'} Python {py_str} {'(>= 3.10 required)' if not py_ok else ''}")

    print()
    print("=" * 55)
    if all_ok:
        print("  All checks passed. Environment is ready.")
    else:
        print("  Some checks failed. Run:")
        print("    pip install -r requirements.txt")
    print("=" * 55)


if __name__ == "__main__":
    main()
