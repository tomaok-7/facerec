import numpy as np
from recognizer import load_app, build_gallery

if __name__ == "__main__":
    app = load_app()
    labels, embs = build_gallery(app, "data/gallery")
    np.savez("embeddings.npz", labels=labels, embs=embs)
    print(f"Saved embeddings for {len(labels)} images across {len(set(labels))} people.")