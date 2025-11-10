import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import time

# Disable eager execution at the VERY BEGINNING
if tf.executing_eagerly():
    tf.compat.v1.disable_eager_execution()
    st.warning("Disabled TensorFlow eager execution for ART compatibility")

# ART imports
from art.estimators.classification import KerasClassifier
from art.attacks.evasion import (
    ProjectedGradientDescent,
    FastGradientMethod,
    BasicIterativeMethod,
    DeepFool
)
from art.defences.preprocessor import (
    SpatialSmoothing,
    FeatureSqueezing,
    GaussianAugmentation
)
from art.preprocessing.preprocessing import Preprocessor

# Custom preprocessor
class DeepFakePreprocessor(Preprocessor):
    def __init__(self):
        super().__init__()
        
    def __call__(self, x, y=None):
        x = x.astype('float32') / 255.0  # Normalize to [0,1]
        return x, y
    
    def estimate_gradient(self, x, gradient):
        return gradient

@st.cache_resource
def load_deepfake_model(model_path="deepfake.h5"):
    try:
        model = load_model(model_path)
        if not hasattr(model, 'loss'):
            model.compile(optimizer='adam', 
                        loss='binary_crossentropy', 
                        metrics=['accuracy'])
        st.success("✅ Model loaded successfully!")
        return model
    except Exception as e:
        st.error(f"❌ Failed to load model: {str(e)}")
        st.stop()

def preprocess_image(img, target_size=(224, 224)):
    try:
        img = img.resize(target_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        st.error(f"❌ Image processing failed: {str(e)}")
        st.stop()

def create_classifier(model):
    try:
        preprocessor = DeepFakePreprocessor()
        classifier = KerasClassifier(
            model=model,
            clip_values=(0, 255),
            use_logits=False,
            preprocessing_defences=preprocessor
        )
        return classifier
    except Exception as e:
        st.error(f"❌ Classifier creation failed: {str(e)}")
        st.stop()

def main():
    st.title("🔍 Deepfake Detection with Adversarial Robustness")
    st.markdown("Upload an image to test against adversarial attacks and defenses")
    
    # Initialize session state
    if 'processed' not in st.session_state:
        st.session_state.processed = False
    
    # Image upload section
    uploaded_file = st.file_uploader("Choose an image...", 
                                   type=["jpg", "jpeg", "png"],
                                   key="file_uploader")
    
    if uploaded_file is None:
        st.info("ℹ️ Please upload an image to begin analysis")
        st.session_state.processed = False
        return
    
    # Display original image immediately
    try:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_column_width=True)
    except Exception as e:
        st.error(f"❌ Failed to open image: {str(e)}")
        return
    
    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Settings")
        model_path = st.text_input("Model path", "deepfake_model.h5")
        
        st.subheader("⚔️ Attack Configuration")
        attack_type = st.selectbox(
            "Attack Type",
            ["PGD", "FGSM", "BIM", "DeepFool"],
            index=0
        )
        
        attack_params = {
            'eps': st.slider("Epsilon (ε)", 0.0, 0.3, 0.1, 0.01),
            'eps_step': st.slider("Epsilon Step", 0.0, 0.1, 0.01, 0.005),
            'max_iter': st.slider("Max Iterations", 1, 20, 10, 1)
        }
        
        st.subheader("🛡️ Defense Configuration")
        defense_types = st.multiselect(
            "Defense Types",
            ["Spatial Smoothing", "Feature Squeezing", "Gaussian Augmentation"],
            default=["Spatial Smoothing"]
        )
        
        defense_params = {
            'Spatial Smoothing': {'window_size': 3},
            'Feature Squeezing': {'bit_depth': 3},
            'Gaussian Augmentation': {'sigma': 9}
        }
    
    # Load model and create classifier
    model = load_deepfake_model(model_path)
    classifier = create_classifier(model)
    
    # Process image when button is clicked
    if st.button("🚀 Analyze Image", type="primary") or st.session_state.processed:
        st.session_state.processed = True
        
        # Preprocess image
        x = preprocess_image(img)
        
        # Original prediction
        with st.spinner('🔮 Making original prediction...'):
            try:
                pred = classifier.predict(x)
                label = np.argmax(pred, axis=1)[0]
                confidence = pred[0][label]
                
                st.subheader("📊 Original Prediction")
                col1, col2 = st.columns(2)
                col1.metric("Prediction", "Fake" if label == 1 else "Real")
                col2.metric("Confidence", f"{confidence:.2%}")
                
                fig, ax = plt.subplots()
                ax.bar(['Real', 'Fake'], pred[0], color=['blue', 'red'])
                ax.set_ylim(0, 1)
                ax.set_ylabel('Confidence')
                st.pyplot(fig)
            except Exception as e:
                st.error(f"❌ Prediction failed: {str(e)}")
                st.stop()
        
        # Apply attack
        with st.spinner(f'💥 Applying {attack_type} attack...'):
            try:
                x_adv = apply_attack(classifier, x, attack_type, attack_params)
                
                st.subheader(f"☠️ Adversarial Attack Results ({attack_type})")
                st.image(x_adv[0].astype('uint8'), 
                        caption="Adversarial Image", 
                        use_column_width=True)
                
                pred_adv = classifier.predict(x_adv)
                label_adv = np.argmax(pred_adv, axis=1)[0]
                confidence_adv = pred_adv[0][label_adv]
                
                col1, col2 = st.columns(2)
                col1.metric("Prediction", "Fake" if label_adv == 1 else "Real")
                col2.metric("Confidence", f"{confidence_adv:.2%}")
                
                fig, ax = plt.subplots()
                ax.bar(['Real', 'Fake'], pred_adv[0], color=['blue', 'red'])
                ax.set_ylim(0, 1)
                ax.set_ylabel('Confidence')
                st.pyplot(fig)
            except Exception as e:
                st.error(f"❌ Attack failed: {str(e)}")
                st.stop()
        
        # Apply defenses
        for defense_type in defense_types:
            with st.spinner(f'🛡️ Applying {defense_type} defense...'):
                try:
                    x_adv_def = apply_defense(x_adv, defense_type, defense_params[defense_type])
                    
                    st.subheader(f"🛡️ Defense Results ({defense_type})")
                    st.image(x_adv_def[0].astype('uint8'), 
                            caption="Defended Image", 
                            use_column_width=True)
                    
                    pred_adv_def = classifier.predict(x_adv_def)
                    label_adv_def = np.argmax(pred_adv_def, axis=1)[0]
                    confidence_adv_def = pred_adv_def[0][label_adv_def]
                    
                    col1, col2 = st.columns(2)
                    col1.metric("Prediction", "Fake" if label_adv_def == 0 else "Real")
                    col2.metric("Confidence", f"{confidence_adv_def:.2%}")
                    
                    fig, ax = plt.subplots()
                    ax.bar(['Real', 'Fake'], pred_adv_def[0], color=['blue', 'red'])
                    ax.set_ylim(0, 1)
                    ax.set_ylabel('Confidence')
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"❌ Defense failed: {str(e)}")
                    continue

if __name__ == "__main__":
    main()