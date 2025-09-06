import streamlit as st
import numpy as np
import cv2
from PIL import Image
from recognizer import load_app, embed_faces, GalleryKNN, compare

st.set_page_config(page_title="Face ID — Weekend Demo")
st.title("Face ID — Weekend Demo")

# Adjustable threshold (lower = stricter; higher = more lenient)
th = st.slider("Match threshold (lower = stricter)", 0.20, 0.80, 0.45, 0.01)

@st.cache_resource
def bootstrap():
    app = load_app()
    data = np.load("embeddings.npz")
    labels, embs = data["labels"], data["embs"]
    knn = GalleryKNN(embs, labels)
    return app, knn

mode = st.radio("Choose mode:", ["Identify (1 photo)", "Verify (2 photos)"])

if mode == "Identify (1 photo)":
    app, knn = bootstrap()
    file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
    if file:
        img = Image.open(file).convert("RGB")
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        detections = embed_faces(app, bgr)

        if not detections:
            st.warning("No face found.")
        else:
            # draw boxes + labels
            vis = bgr.copy()
            for bbox, emb in detections:
                label, dist = knn.predict(emb, threshold=th)
                x1, y1, x2, y2 = bbox
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
                tag = f"{label} (dist={dist:.3f})"
                cv2.putText(vis, tag, (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
            st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption="Identify result")
            st.caption("Tip: if your own photos show as 'Unknown', increase the threshold to 0.50.")

else:  # Verify (2 photos)
    app, _ = bootstrap()
    c1, c2 = st.columns(2)
    with c1:
        f1 = st.file_uploader("Photo A", type=["jpg","jpeg","png"], key="a")
    with c2:
        f2 = st.file_uploader("Photo B", type=["jpg","jpeg","png"], key="b")

    if f1 and f2:
        img1 = cv2.cvtColor(np.array(Image.open(f1).convert("RGB")), cv2.COLOR_RGB2BGR)
        img2 = cv2.cvtColor(np.array(Image.open(f2).convert("RGB")), cv2.COLOR_RGB2BGR)

        det1 = embed_faces(app, img1)
        det2 = embed_faces(app, img2)

        if not det1 or not det2:
            st.warning("Couldn’t find a face in one or both images.")
        else:
            emb1 = det1[0][1]
            emb2 = det2[0][1]
            dist = compare(emb1, emb2)

            st.metric("Cosine distance", f"{dist:.3f}")
            verdict = "Same person ✅" if dist < th else "Different ❌"
            st.write("**Verdict:**", verdict)

            # show the two images side-by-side for clarity
            c1, c2 = st.columns(2)
            c1.image(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB), caption="Photo A")
            c2.image(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB), caption="Photo B")

st.write("---")
st.caption(
    "How it works: InsightFace → ArcFace embeddings → cosine distance. "
    "Lower distance = more similar. Tune the threshold if your pics say 'Different'."
)