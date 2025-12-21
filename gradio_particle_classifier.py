import gradio as gr
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, initializers
import numpy as np
from PIL import Image
import os

print("="*60)
print("🔬 Particle Classification Model - Gradio Interface")
print("="*60)
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
print("="*60)

# ============================================================================
# PREPROCESSING CONSTANTS
# ============================================================================
p995_values = np.array([0.45918924, 0.4584835, 0.4572118], dtype=np.float32)
mean_nz_values = np.array([0.12714121, 0.12814634, 0.12842827], dtype=np.float32)
std_nz_values = np.array([0.15315762, 0.15323147, 0.15298514], dtype=np.float32)

p995_tf = tf.constant(p995_values, dtype=tf.float32)
mean_tf = tf.constant(mean_nz_values, dtype=tf.float32)
std_tf = tf.constant(std_nz_values, dtype=tf.float32)

CLASS_NAMES = {0: 'electron', 1: 'gamma', 2: 'muon', 3: 'pion', 4: 'proton'}

@tf.function
def sparse_preproc(x):
    """Physics-aware preprocessing function"""
    x = tf.cast(x, tf.float32)
    x = tf.maximum(x, 0.0)
    x = tf.minimum(x, p995_tf) / tf.maximum(p995_tf, 1e-6)
    x = tf.math.log1p(x)
    nz = tf.cast(x > 0.0, tf.float32)
    x = nz * ((x - mean_tf) / std_tf)
    return x

# ============================================================================
# MODEL ARCHITECTURE (matching your trained model)
# ============================================================================
he = initializers.HeNormal()

def conv_block_multiscale(x, filters, dropout=0.0):
    """Multi-scale convolution block with dilated convolutions"""
    x1 = layers.Conv2D(filters//3, 3, padding="same", activation="relu", kernel_initializer=he)(x)
    x2 = layers.Conv2D(filters//3, 3, padding="same", dilation_rate=2, activation="relu", kernel_initializer=he)(x)
    x3 = layers.Conv2D(filters//3, 3, padding="same", dilation_rate=3, activation="relu", kernel_initializer=he)(x)
    x = layers.Concatenate()([x1, x2, x3])
    x = layers.Conv2D(filters, 3, padding="same", activation="relu", kernel_initializer=he)(x)
    if dropout > 0:
        x = layers.SpatialDropout2D(dropout)(x)
    return x

def build_model():
    """Build the exact model architecture"""
    inp = keras.Input(shape=(128, 128, 3))
    x = layers.Lambda(sparse_preproc, name="sparse_preproc")(inp)
    
    # Multi-scale feature extraction
    x = conv_block_multiscale(x, 48, dropout=0.0)
    x = layers.MaxPooling2D(2)(x)
    x = conv_block_multiscale(x, 96, dropout=0.05)
    x = layers.MaxPooling2D(2)(x)
    x = conv_block_multiscale(x, 192, dropout=0.08)
    x = layers.MaxPooling2D(2)(x)
    x = conv_block_multiscale(x, 288, dropout=0.10)
    
    # Additional refinement layer (384 filters!)
    x = layers.Conv2D(384, 3, padding="same", activation="relu", kernel_initializer=he)(x)
    x = layers.SpatialDropout2D(0.10)(x)
    
    # Global pooling
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)
    x = layers.Concatenate()([gap, gmp])
    
    # Dense layers (384 → 192)
    x = layers.Dense(384, activation="relu", kernel_initializer=he, kernel_regularizer=regularizers.l2(2e-4))(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(192, activation="relu", kernel_initializer=he, kernel_regularizer=regularizers.l2(2e-4))(x)
    x = layers.Dropout(0.30)(x)
    
    # Quantum features + output
    q = layers.Dense(4, activation="tanh", name="quantum_features", kernel_initializer=he)(x)
    out = layers.Dense(5, activation="softmax", dtype="float32", kernel_initializer=he)(q)
    
    return keras.Model(inp, out, name="PhysicsAware_CNN")

# ============================================================================
# LOAD MODEL
# ============================================================================
def load_model_weights():
    """Load model with weights"""
    # Try different weight file names
    weight_files = [
        'model_weights_only.weights.h5',
        'model_weights_only.h5',
        'best_physics_aware.h5'
    ]
    
    weights_path = None
    for wf in weight_files:
        if os.path.exists(wf):
            weights_path = wf
            break
    
    if weights_path is None:
        print("❌ No weight file found!")
        print(f"   Looking for: {weight_files}")
        return None
    
    try:
        print(f"\n🔄 Building model architecture...")
        tf.keras.backend.clear_session()
        model = build_model()
        print(f"✓ Model built: {len(model.layers)} layers")
        print(f"   Input: {model.input_shape}")
        print(f"   Output: {model.output_shape}")
        
        print(f"\n🔄 Loading weights from: {weights_path}")
        model.load_weights(weights_path)
        print(f"✓ Weights loaded successfully!")
        
        # Test prediction
        print(f"\n🧪 Testing model...")
        test_input = np.random.rand(1, 128, 128, 3).astype(np.float32)
        test_pred = model.predict(test_input, verbose=0)
        print(f"✓ Test prediction works! Output sum: {test_pred.sum():.4f}")
        
        print("="*60)
        return model
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None

MODEL = load_model_weights()

if MODEL is None:
    print("\n⚠️  WARNING: Model not loaded! Check if weight file exists.")

# ============================================================================
# IMAGE PREPROCESSING
# ============================================================================
def preprocess_image(image):
    """Preprocess image for model"""
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Handle different image formats
    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[-1] == 4:
        image = image[..., :3]
    
    # Normalize
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    
    # Resize to 128x128
    image_resized = tf.image.resize(image, [128, 128], method='bilinear')
    
    # Add batch dimension
    return tf.expand_dims(image_resized, 0).numpy()

# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================
def predict_single(image):
    """Predict on single image"""
    if MODEL is None:
        return {}, "❌ **Model not loaded**\n\nCheck terminal for errors."
    
    if image is None:
        return {}, "⚠️ Please upload an image."
    
    try:
        print("\n" + "="*60)
        print("🔍 Starting prediction...")
        
        img_array = preprocess_image(image)
        print(f"📊 Preprocessed shape: {img_array.shape}")
        
        predictions = MODEL.predict(img_array, verbose=0)[0]
        print(f"✅ Predictions: {predictions}")
        
        results = {CLASS_NAMES[i]: float(predictions[i]) for i in range(5)}
        
        top_idx = np.argmax(predictions)
        top_class = CLASS_NAMES[top_idx]
        confidence = predictions[top_idx]
        
        output = f"# 🎯 {top_class.upper()}\n\n"
        output += f"**Confidence: {confidence:.2%}**\n\n---\n\n"
        output += "## All Probabilities:\n\n"
        
        for idx in np.argsort(predictions)[::-1]:
            prob = predictions[idx]
            bar = "█" * int(prob * 40) + "░" * (40 - int(prob * 40))
            output += f"**{CLASS_NAMES[idx].capitalize()}**  \n"
            output += f"`{bar}` {prob:.4f} ({prob*100:.2f}%)\n\n"
        
        print("="*60)
        return results, output
        
    except Exception as e:
        error = f"❌ **Error:** {str(e)}\n\nCheck terminal for details."
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return {}, error

def predict_batch(files):
    """Predict on multiple images"""
    if MODEL is None:
        return "❌ Model not loaded"
    
    if not files:
        return "⚠️ No images uploaded"
    
    try:
        results = f"# 📊 Batch Results ({len(files)} images)\n\n"
        
        for idx, file in enumerate(files, 1):
            print(f"\n🔍 Processing {idx}/{len(files)}: {file.name}")
            
            image = Image.open(file.name)
            img_array = preprocess_image(image)
            preds = MODEL.predict(img_array, verbose=0)[0]
            
            top_idx = np.argmax(preds)
            top_class = CLASS_NAMES[top_idx]
            
            results += f"## {idx}. `{os.path.basename(file.name)}`\n\n"
            results += f"🎯 **{top_class.upper()}** ({preds[top_idx]:.2%})\n\n"
            results += "Top-3: "
            
            top3 = np.argsort(preds)[::-1][:3]
            results += ", ".join([f"{CLASS_NAMES[i]} ({preds[i]:.3f})" for i in top3])
            results += "\n\n---\n\n"
        
        return results
        
    except Exception as e:
        return f"❌ Error: {str(e)}"

# ============================================================================
# GRADIO INTERFACE
# ============================================================================
status = "✅ **Model Ready**" if MODEL else "❌ **Model Not Loaded**"

with gr.Blocks(title="Particle Classifier") as demo:
    gr.Markdown(f"""
    # 🔬 Particle Classification Model
    
    {status}
    
    **Particle Classes:** Electron · Gamma · Muon · Pion · Proton  
    **Architecture:** Physics-Aware Multi-Scale CNN  
    **Input:** 256×256 RGB (auto-resized to 128×128)  
    **Preprocessing:** Log-scaling + normalization  
    
    **TensorFlow {tf.__version__}** · **GPU:** {len(tf.config.list_physical_devices('GPU')) > 0}
    """)
    
    with gr.Tabs():
        with gr.TabItem("🖼️ Single Image"):
            with gr.Row():
                with gr.Column():
                    img_input = gr.Image(type="pil", label="Upload Particle Image")
                    btn_single = gr.Button("🔍 Classify Particle", variant="primary", size="lg")
                
                with gr.Column():
                    label_output = gr.Label(num_top_classes=5, label="Class Probabilities")
                    text_output = gr.Markdown(label="Detailed Results")
            
            btn_single.click(predict_single, img_input, [label_output, text_output])
            
            # Add examples if available
            examples = [f for f in os.listdir('.') if f.startswith('image_') and f.endswith('.png')]
            if examples:
                gr.Examples(
                    [[f] for f in sorted(examples)[:5]],
                    img_input,
                    label="📁 Sample Images from ROOT Files"
                )
        
        with gr.TabItem("📁 Batch Processing"):
            with gr.Row():
                with gr.Column():
                    files_input = gr.File(
                        file_count="multiple",
                        file_types=["image"],
                        label="Upload Multiple Images"
                    )
                    btn_batch = gr.Button("🔍 Classify All", variant="primary", size="lg")
                
                with gr.Column():
                    batch_output = gr.Markdown(label="Batch Results")
            
            btn_batch.click(predict_batch, files_input, batch_output)
    
    gr.Markdown("""
    ---
    ### 📖 How to Use
    1. Upload PNG images extracted from ROOT files
    2. Images are automatically preprocessed (resize + physics-aware normalization)
    3. View predictions with confidence scores
    4. Check terminal for detailed logs
    
    ### 🔧 Model Details
    - **Multi-scale feature extraction** with dilated convolutions (1×, 2×, 3× dilation)
    - **Physics-aware preprocessing** (log-scaling, robust normalization)
    - **Global pooling** for translation invariance
    - **Quantum-inspired features** before final classification
    
    ### ⚙️ Technical
    - Model file: `model_weights_only.weights.h5`
    - Training: ~80% train accuracy, ~65% validation accuracy
    - Trained on particle detector data from ROOT files
    """)

if __name__ == "__main__":
    print("\n🚀 Launching Gradio Interface...\n")
    demo.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )
