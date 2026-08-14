import os
import numpy as np

def main():
    for ds in ["nslkdd", "unsw", "awid"]:
        path = f"data/processed/{ds}"
        files = ["train_X.npy", "train_y.npy", "test_X.npy", "test_y.npy"]
        missing = [f for f in files if not os.path.exists(f"{path}/{f}")]
        if missing:
            print(f"[XX] {ds}: missing {missing}")
        else:
            X = np.load(f"{path}/train_X.npy")
            y = np.load(f"{path}/train_y.npy")
            print(f"[OK] {ds}: train_X={X.shape}  train_y={y.shape}")



if __name__ == "__main__":
    main()
