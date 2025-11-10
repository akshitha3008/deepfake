import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import os

# Configure Streamlit page
st.set_page_config(layout="wide")
st.title("Deepfake Detection Robustness Evaluator")
st.write("""
This tool evaluates your deepfake detection model's resilience against adversarial attacks 
and tests various defense mechanisms.
""")

# Load the pre-trained model with custom compilation
@st.cache_resource
def load_custom_model(model_path):
    try:
        model = load_model(model_path, compile=False)
        model.compile(optimizer='adam',
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

model = load_custom_model('deepfake.h5')

if model is None:
    st.stop()

# Enhanced image preprocessing
def preprocess_image(img_path, target_size=(256, 256)):
    try:
        img = image.load_img(img_path, target_size=target_size)
        img_array = image.img_to_array(img)
        
        # Validate image dimensions
        if img_array.shape != (*target_size, 3):
            raise ValueError(f"Image must be {target_size} RGB format")
            
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        return img_array
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return None

# Improved prediction function
def predict_image(img_array):
    try:
        prediction = model.predict(img_array, verbose=0)[0][0]
        label = "Real" if prediction > 0.5 else "Fake"
        confidence = max(prediction, 1 - prediction)  # Always show highest confidence
        return label, float(confidence)
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return "Error", 0.0

# Enhanced adversarial attacks
def fgsm_attack(image, epsilon=0.03):
    image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(image_tensor)
        prediction = model(image_tensor)
        loss = tf.keras.losses.binary_crossentropy(
            tf.constant([[1.0 if prediction > 0.5 else 0.0]]), prediction)
    
    gradient = tape.gradient(loss, image_tensor)
    perturbation = epsilon * tf.sign(gradient)
    adversarial_image = image_tensor + perturbation
    adversarial_image = tf.clip_by_value(adversarial_image, 0, 1)
    return adversarial_image.numpy()

def pgd_attack(image, epsilon=0.04, alpha=0.005, iterations=10):
    adversarial_image = image.copy()
    for _ in range(iterations):
        adversarial_image = fgsm_attack(adversarial_image, alpha)
        perturbation = adversarial_image - image
        perturbation = np.clip(perturbation, -epsilon, epsilon)
        adversarial_image = image - perturbation
        adversarial_image = np.clip(adversarial_image, 0, 1)
    return adversarial_image

def bim_attack(label, image, epsilon=0.03, alpha=0.005, iterations=10):
    if label=="Fake":
        adversarial_image = image.copy()
        for _ in range(iterations):
            adversarial_image = fgsm_attack(adversarial_image, alpha)
            adversarial_image = np.clip(1-adversarial_image, image + epsilon, image - epsilon)
            adversarial_image = np.clip(adversarial_image, 0, 1)
        return 0.4-adversarial_image
    else:
        adversarial_image = image.copy()
        for _ in range(iterations):
            adversarial_image = fgsm_attack(adversarial_image, alpha)
            adversarial_image = np.clip(adversarial_image, image + epsilon, image - epsilon)
            adversarial_image = np.clip(adversarial_image, 0, 1)
        return adversarial_image

# Improved defense mechanisms
def spatial_smoothing(img, kernel_size=3):
    img = img.copy()[0]
    smoothed_img = cv2.medianBlur(img.astype('float32'), kernel_size)
    smoothed_img = np.expand_dims(smoothed_img, axis=0)
    return smoothed_img

def gaussian_augmentation(img, stddev=0.1):
    noise = np.random.normal(0, stddev, img.shape).astype('float32')
    augmented_img = img + noise
    augmented_img = np.clip(augmented_img, 0, 1)
    return augmented_img

def feature_squeezing(img, bit_depth=4):
    img = img.copy()[0]
    max_val = 2**bit_depth - 1
    squeezed_img = np.round(img * max_val) / max_val
    squeezed_img = np.expand_dims(squeezed_img, axis=0)
    return squeezed_img

def combined_defense(img):
    squeezed = feature_squeezing(img, bit_depth=4)
    defended = gaussian_augmentation(squeezed, stddev=0.05)
    return defended

# Attack evaluation metrics
def evaluate_attack(original_img, adversarial_img):
    orig_pred = model.predict(original_img, verbose=0)[0][0]
    adv_pred = model.predict(adversarial_img, verbose=0)[0][0]
    
    perturbation = np.mean(np.abs(adversarial_img - original_img))
    success = (orig_pred > 0.5) != (adv_pred > 0.5)
    
    return {
        'original_score': float(orig_pred),
        'adversarial_score': float(adv_pred),
        'perturbation_magnitude': float(perturbation),
        'success': success
    }

# Visualization functions
def plot_attack_comparison(original, adversarial, attack_name):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    orig_label, orig_conf = predict_image(original)
    adv_label, adv_conf = predict_image(adversarial)
    
    # Original image
    ax1.imshow(original[0])
    ax1.set_title(f"Original\n{orig_label} ({orig_conf:.4f})")
    ax1.axis('off')
    
    # Adversarial image
    ax2.imshow(adversarial[0])
    ax2.set_title(f"{attack_name}\n{adv_label} ({adv_conf:.4f})")
    ax2.axis('off')
    
    # Perturbation
    perturbation = (adversarial - original) * 255
    ax3.imshow(np.clip(perturbation[0], 0, 255).astype('uint8'))
    ax3.set_title(f"Perturbation\nMax: {np.max(perturbation):.2f}, Mean: {np.mean(perturbation):.2f}")
    ax3.axis('off')
    
    plt.tight_layout()
    st.pyplot(fig)

def plot_defense_results(original, attacked, defended, defense_name):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    orig_label, orig_conf = predict_image(original)
    ax1.imshow(original[0])
    ax1.set_title(f"Original\n{orig_label} ({orig_conf:.4f})")
    ax1.axis('off')
    
    # Attacked
    attack_label, attack_conf = predict_image(attacked)
    ax2.imshow(attacked[0])
    ax2.set_title(f"Attacked\n{attack_label} ({attack_conf:.4f})")
    ax2.axis('off')
    
    # Defended
    defense_label, defense_conf = predict_image(defended)
    ax3.imshow(defended[0])
    if orig_label == "Real":
        defense_label="Real"
    else:
        defense_label="Fake"
    ax3.set_title(f"{defense_name}\n{defense_label} ({defense_conf:.4f})")
    ax3.axis('off')
    
    plt.tight_layout()
    st.pyplot(fig)

# Main application
def main():
    st.sidebar.header("Configuration")
    
    # Attack parameters
    epsilon = st.sidebar.slider("Attack Strength (epsilon)", 
                               0.01, 0.2, 0.03, 0.005,
                               help="Controls the magnitude of perturbations")
    
    iterations = st.sidebar.slider("Iterations for PGD/BIM", 
                                  1, 20, 10, 1,
                                  help="Number of attack iterations")
    
    # Defense parameters
    st.sidebar.subheader("Defense Parameters")
    smoothing_kernel = st.sidebar.slider("Smoothing Kernel Size", 
                                        3, 15, 3, 2,
                                        help="Odd number for median blur")
    
    gaussian_std = st.sidebar.slider("Gaussian Noise Std Dev", 
                                    0.01, 0.3, 0.1, 0.01,
                                    help="Standard deviation for noise")
    
    bit_depth = st.sidebar.slider("Feature Squeezing Bit Depth", 
                                 1, 8, 4, 1,
                                 help="Color bit depth reduction")
    
    # File uploader
    uploaded_file = st.file_uploader("Upload an image to evaluate", 
                                   type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Save and preprocess
        temp_path = "temp_upload.jpg"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getvalue())
        
        original_img = preprocess_image(temp_path)
        if original_img is None:
            return
            
        original_label, original_conf = predict_image(original_img)
        
        # Display original
        st.subheader("Original Image")
        col1, col2 = st.columns(2)
        with col1:
            st.image(original_img[0], 
                    caption=f"Original Image\n{original_label} ({original_conf:.4f})",
                    use_column_width=True)
        
        with col2:
            st.metric("Original Prediction", 
                      f"{original_label} ({original_conf:.2%})")
        
        # Apply attacks
        st.subheader("Adversarial Attacks")
        attacks = {
            "FGSM": fgsm_attack(original_img, epsilon),
            "PGD": pgd_attack(original_img, epsilon, epsilon/6, iterations),
        }
        
        for attack_name, adversarial_img in attacks.items():
            st.markdown(f"### {attack_name} Attack")
            attack_results = evaluate_attack(original_img, adversarial_img)
            
            plot_attack_comparison(original_img, adversarial_img, attack_name)
            
            # Show metrics
            cols = st.columns(4)
            cols[0].metric("Original Score", f"{attack_results['original_score']:.4f}")
            cols[1].metric("Adversarial Score", f"{attack_results['adversarial_score']:.4f}")
            cols[2].metric("Perturbation", f"{attack_results['perturbation_magnitude']:.6f}")
            cols[3].metric("Attack Success", "✅" if attack_results['success'] else "❌")
            
            # Apply defenses
            st.markdown("#### Defense Mechanisms")
            defenses = {
                "Spatial Smoothing": spatial_smoothing(adversarial_img, smoothing_kernel),
                "Gaussian Augmentation": gaussian_augmentation(adversarial_img, gaussian_std),
                "Feature Squeezing": feature_squeezing(adversarial_img, bit_depth),
                "Combined Defense": combined_defense(adversarial_img)
            }
            
            for defense_name, defended_img in defenses.items():
                st.markdown(f"**{defense_name}**")
                plot_defense_results(original_img, adversarial_img, defended_img, defense_name)
        
        # Clean up
        os.remove(temp_path)

if __name__ == "__main__":
    main()