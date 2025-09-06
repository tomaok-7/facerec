import os, glob
import numpy as np
import cv2
from typing import List, Tuple
from insightface.app import FaceAnalysis
from sklearn.neighbors import NearestNeighbors

def load_app(det_size=(640, 640)) -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=0, det_size=det_size)  # CPU
    return app

def embed_faces(app: FaceAnalysis, image_bgr: np.ndarray):
    faces = app.get(image_bgr)
    return [(f.bbox.astype(int), f.normed_embedding) for f in faces]

def build_gallery(app: FaceAnalysis, gallery_root: str):
    labels, embs = [], []
    for person_dir in sorted(glob.glob(os.path.join(gallery_root, "*"))):
        if not os.path.isdir(person_dir):
            continue
        label = os.path.basename(person_dir)
        for img_path in glob.glob(os.path.join(person_dir, "*")):
            img = cv2.imread(img_path)
            if img is None:
                continue
            faces = app.get(img)
            if not faces:
                continue
            # largest face
            face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
            labels.append(label)
            embs.append(face.normed_embedding)
    if not embs:
        raise RuntimeError("No embeddings found. Add some face photos under data/gallery/*")
    embs = np.vstack(embs)
    return np.array(labels), embs

class GalleryKNN:
    def __init__(self, embeddings: np.ndarray, labels: np.ndarray, metric="cosine"):
        self.labels = labels
        self.nn = NearestNeighbors(n_neighbors=1, metric=metric)
        self.nn.fit(embeddings)

    def predict(self, emb: np.ndarray, threshold: float = 0.35):
        dist, idx = self.nn.kneighbors(emb.reshape(1, -1), return_distance=True)
        dist, idx = float(dist[0][0]), int(idx[0][0])
        label = self.labels[idx]
        is_match = dist < threshold
        return (label if is_match else "Unknown"), dist

def compare(emb1: np.ndarray, emb2: np.ndarray) -> float:
    # cosine distance (0 = identical)
    sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1)*np.linalg.norm(emb2) + 1e-12)
    return 1 - sim