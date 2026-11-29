"""FR-05 image-upload UI.  Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from leaflens import config as C
from leaflens.models import load_model
from leaflens.predict import predict_image

st.set_page_config(page_title="LeafLens", page_icon="🍃")
st.title("🍃 LeafLens - leaf appearance classifier")
st.warning(C.SCOPE_NOTICE)


@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except FileNotFoundError as e:
    st.error(f"No trained model found. Run the pipeline first. ({e})")
    st.stop()

st.caption(f"Model version: {model.version} | abstention threshold {model.abstain_threshold:.2f}")
st.info("Privacy: images are processed in memory only. Nothing is saved or uploaded to any cloud service.")
ok = st.checkbox("I took this photo or have the owner's permission to use it (NFR-01).")
up = st.file_uploader("Upload a leaf photo (JPG/PNG)", type=["jpg", "jpeg", "png"], disabled=not ok)
if up is not None and ok:
    r = predict_image(up, model)
    if r["status"] == "error":
        st.error(r["message"]); st.stop()
    st.image(up, caption="Your upload", use_container_width=True)
    for w in r["warnings"]:
        st.warning("Quality warning: " + w)
    q = r["quality"]
    with st.expander("Image quality metrics"):
        st.json({k: q[k] for k in ("blur_score", "brightness", "clutter_score")})
    if r["status"] == "abstain":
        st.error("No reliable answer - the model abstains.")
        for x in r["reasons"]:
            st.write("-", x)
        st.write(f"Best guess (not reliable): **{r['top_guess']}** ({r['confidence']:.0%})")
    else:
        st.success(f"Looks like: **{r['label']}**  (confidence {r['confidence']:.0%})")
    st.bar_chart(r["probabilities"])
    st.caption(r["disclaimer"])
