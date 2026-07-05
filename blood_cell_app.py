import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import os
from PIL import Image

st.set_page_config(
    page_title='Blood Cell Classifier',
    page_icon='🧫',
    layout='centered')

# Clinical descriptions for each class
CELL_INFO = {
    'basophil':     ('Rare WBC (~0.1-1% of WBCs). '
                     'Elevated in allergic reactions, asthma, and certain leukaemias.'),
    'eosinophil':   ('WBC (~1-4% of WBCs). '
                     'Elevated in allergies, parasitic infections, and eosinophilic disorders.'),
    'erythroblast': ('Immature red blood cell precursor. '
                     'ABNORMAL if found in peripheral blood. '
                     'Seen in severe anaemia, leukaemia, bone marrow stress.'),
    'lymphocyte':   ('Key immune WBC (~20-40% of WBCs). '
                     'Elevated in viral infections, lymphoma, lymphocytic leukaemia.'),
    'monocyte':     ('Largest WBC (~2-8% of WBCs). '
                     'Elevated in chronic infections and monocytic leukaemia.'),
    'platelet':     ('Tiny cell fragment for blood clotting. '
                     'Low = bleeding risk (thrombocytopenia). High = clot risk (thrombocytosis).'),
}

ALERT_CLASSES = {'erythroblast'}  # always flag these as clinically significant

@st.cache_resource
def load_model():
    model       = tf.keras.models.load_model('saved_models/final_best_model.keras')
    class_names = joblib.load('saved_models/class_names.pkl')
    img_size    = joblib.load('saved_models/img_size.pkl')
    meta        = joblib.load('saved_models/metadata.pkl')
    return model, class_names, img_size, meta

model, CLASS_NAMES, IMG_SIZE, meta = load_model()

# Header
st.title('🧫 Blood Cell Image Classifier')
st.markdown(
    f"**Model:** `{meta.get('best_backbone','CNN')}` &nbsp;|&nbsp; "
    f"**Test Accuracy:** `{meta.get('test_accuracy',0):.3f}` &nbsp;|&nbsp; "
    f"**Macro F1:** `{meta.get('macro_f1',0):.3f}`")
st.warning('⚠️ For **educational purposes only** — not a substitute for clinical diagnosis.')
st.divider()

# Image upload
st.subheader('📷 Upload a Blood Cell Image')
uploaded = st.file_uploader(
    'Choose a microscope image (JPG, PNG)',
    type=['jpg','jpeg','png'],
    help='Upload a blood cell microscopy image. The model will classify it into one of 6 types.')

if uploaded is not None:
    img = Image.open(uploaded).convert('RGB')
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(img, caption='Uploaded Image', use_container_width=True)
        st.write(f'Size: {img.size[0]}×{img.size[1]} px')

    # Preprocess
    img_resized = img.resize(IMG_SIZE)
    img_array  = np.array(img_resized, dtype=np.float32) / 255.0
    img_array  = np.expand_dims(img_array, axis=0)

    with col2:
        with st.spinner('Classifying...'):
            preds = model.predict(img_array, verbose=0)[0]
        pred_idx   = int(np.argmax(preds))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(preds[pred_idx])

        # Result box
        if pred_class in ALERT_CLASSES:
            st.error(f'### ⚠️ {pred_class.upper()}\n**Confidence: {confidence:.1%}**\n\nClinically significant finding!')
        elif confidence >= 0.90:
            st.success(f'### ✅ {pred_class.upper()}\n**Confidence: {confidence:.1%}**')
        else:
            st.warning(f'### 🟡 {pred_class.upper()}\n**Confidence: {confidence:.1%}** (moderate — verify manually)')

    # Clinical info
    st.divider()
    st.subheader('📋 Clinical Information')
    if pred_class in CELL_INFO:
        st.info(f'**{pred_class.capitalize()}:** {CELL_INFO[pred_class]}')

    # Probability bar chart
    st.subheader('📊 Probability for All Classes')
    prob_df = pd.DataFrame({'Cell Type': CLASS_NAMES, 'Probability': preds})
    prob_df = prob_df.sort_values('Probability', ascending=True)
    st.bar_chart(prob_df.set_index('Cell Type'))

    # Expandable details table
    with st.expander('📋 Full Probability Table'):
        prob_df_sorted = prob_df.sort_values('Probability', ascending=False)
        prob_df_sorted['Probability %'] = (prob_df_sorted['Probability'] * 100).round(2)
        st.dataframe(prob_df_sorted[['Cell Type','Probability %']], use_container_width=True)

    if confidence < 0.70:
        st.warning('⚠️ Low confidence prediction. The image may not be a clear blood cell. Consider reviewing manually.')

else:
    st.info('👈 Upload a blood cell image on the left to get a prediction.')
    with st.expander('🔬 About the 6 Classes'):
        for cls, desc in CELL_INFO.items():
            st.write(f'**{cls.capitalize()}:** {desc}')
