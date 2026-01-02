import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from keras.preprocessing import image

# --------------------
# Load Disease Model
# --------------------
disease_model = tf.keras.models.load_model(
    r"C:\Users\djuid\Downloads\rice crop disease detection\crop_health_model.keras"
)


# Class names from your disease classification model
disease_classes = [
    'Coconut Caterpillar Infestation',
    'Coconut caterpillar infestation_Leaflets',
    'Healthy Coconut_Leaves',
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Water content loss with dehydration_DryingofLeaflets',
    'Water content loss with dehydration_Flaccidity',
    'Water content loss with dehydration_Yellowing',
    'bacterial_leaf_blight',
    'bacterial_leaf_streak',
    'bakanae',
    'brown_spot',
    'grassy_stunt_virus',
    'healthy_rice_plant',
    'narrow_brown_spot',
    'ragged_stunt_virus',
    'rice_blast',
    'rice_false_smut',
    'sheath_blight',
    'sheath_rot',
    'stem_rot',
    'tungro_virus'
]

# --------------------
# Simple Rule-Based Recommendations
# --------------------
# --------------------
# Enhanced Rule-Based Recommendations (Bilingual)
# --------------------
recommendations = {
    "rice_blast": {
        "medicine": """💊 **English:** Use *Tricyclazole 75% WP* @ 0.6 g per litre of water. 
Mix thoroughly and spray on the rice leaves once every 10–12 days during infection.  
🌐 **മലയാളം:** *ട്രൈസൈക്ലസോൾ 75% WP* ഒരു ലിറ്റർ വെള്ളത്തിന് 0.6 ഗ്രാം വീതം കലർത്തി 
നെല്ലിൻറെ ഇലകളിൽ 10–12 ദിവസത്തിലൊരിക്കൽ തളിക്കണം.""",
        
        "fertilizer": """🌾 **English:** Avoid excess urea. Maintain a balanced nitrogen supply and 
add potash-rich fertilizers to strengthen the plant.  
🌐 **മലയാളം:** അമിതമായ യൂരിയ ഒഴിവാക്കുക. സസ്യത്തിന് ആവശ്യത്തിന് മാത്രമേ 
നൈട്രജൻ നൽകാവൂ. പൊട്ടാഷ് കൂടുതലുള്ള വളം ചേർക്കുന്നത് രോഗ പ്രതിരോധശേഷി കൂട്ടും.""",
        
        "home_remedy": """🏡 **English:** Farmers can spray diluted cow dung extract or neem leaf 
extract to naturally reduce spore spread.  
🌐 **മലയാളം:** പശുവിൻ ചാണകച്ചാറോ വേപ്പില ചാറോ കലർത്തി തളിക്കുന്നത് 
സ്വാഭാവികമായി രോഗവ്യാപനം കുറയ്ക്കാൻ സഹായിക്കും."""
    },

    "bacterial_leaf_blight": {
        "medicine": """💊 **English:** Apply *Copper oxychloride 50% WP* @ 2 g per litre water. 
Spray evenly over the affected plants.  
🌐 **മലയാളം:** *കാപ്പർ ഓക്സിക്ലോറൈഡ് 50% WP* ഒരു ലിറ്റർ വെള്ളത്തിന് 2 ഗ്രാം 
വീതം കലക്കി രോഗബാധിതമായ ചെടികളിൽ തളിക്കുക.""",

        "fertilizer": """🌾 **English:** Avoid excess nitrogen. Use potash-based fertilizers for 
better resistance.  
🌐 **മലയാളം:** അമിതമായ നൈട്രജൻ ഒഴിവാക്കുക. പൊട്ടാഷ് കൂടുതലുള്ള വളം 
ഉപയോഗിക്കുന്നത് നല്ലതാണ്.""",

        "home_remedy": """🏡 **English:** Mix turmeric powder with cow urine and spray weekly as a 
preventive method.  
🌐 **മലയാളം:** മഞ്ഞൾപ്പൊടിയും പശുവിൻ മൂത്രവും ചേർത്ത് ആഴ്ചയിൽ ഒരിക്കൽ 
തളിക്കുന്നത് രോഗം പിടിപെടുന്നത് കുറയ്ക്കും."""
    },

    "Coconut Caterpillar Infestation": {
        "medicine": """💊 **English:** Spray *Quinalphos 25 EC* @ 2 ml per litre of water on the 
affected fronds.  
🌐 **മലയാളം:** രോഗബാധിതമായ ഇലകളിൽ *ക്വിനാൽഫോസ് 25 EC* ഒരു ലിറ്റർ വെള്ളത്തിന് 
2 മില്ലി വീതം കലക്കി തളിക്കുക.""",

        "fertilizer": """🌾 **English:** Apply organic manure enriched with neem cake to improve soil 
health and control pests naturally.  
🌐 **മലയാളം:** വേപ്പിൻ കേക്ക് ചേർത്ത ജൈവവളം കൊടുക്കുന്നത് മണ്ണിൻറെ ആരോഗ്യം 
മെച്ചപ്പെടുത്തുകയും കീടങ്ങളെ നിയന്ത്രിക്കുകയും ചെയ്യും.""",

        "home_remedy": """🏡 **English:** Release *Trichogramma* parasites to naturally control 
caterpillars. Farmers can also spray neem oil.  
🌐 **മലയാളം:** *ട്രിക്കോഗ്രാമ* പരാന്നുകൾ വിടുന്നതിലൂടെ കീടങ്ങളെ സ്വാഭാവികമായി 
നിയന്ത്രിക്കാം. വേപ്പെണ്ണ തളിച്ചാലും ഫലപ്രദമാണ്."""
    },

    "Pepper__bell___Bacterial_spot": {
        "medicine": """💊 **English:** Spray *Copper hydroxide 77% WP* @ 2 g per litre water.  
🌐 **മലയാളം:** *കാപ്പർ ഹൈഡ്രോക്സൈഡ് 77% WP* ഒരു ലിറ്റർ വെള്ളത്തിന് 2 ഗ്രാം വീതം 
കലക്കി തളിക്കുക.""",

        "fertilizer": """🌾 **English:** Apply farmyard manure along with potassium fertilizers for 
healthy pepper growth.  
🌐 **മലയാളം:** വളർച്ചയ്ക്കായി വളപ്പൊടി (farmyard manure) കൂടാതെ പൊട്ടാഷ് വളവും ചേർത്ത് നൽകുക.""",

        "home_remedy": """🏡 **English:** Prepare a spray with garlic and turmeric extract and spray 
twice weekly to reduce infection.  
🌐 **മലയാളം:** വെളുത്തുള്ളിയും മഞ്ഞളും അരച്ച് വെള്ളത്തിൽ കലക്കി 
ആഴ്ചയിൽ രണ്ടുതവണ തളിക്കുന്നത് രോഗവ്യാപനം കുറയ്ക്കാൻ സഹായിക്കും."""
    },

    "default": {
        "medicine": """💊 **English:** No serious disease detected. Continue regular monitoring.  
🌐 **മലയാളം:** വലിയൊരു രോഗബാധ കണ്ടെത്തിയിട്ടില്ല. പതിവായി 
പരിശോധിച്ച് വിള പരിപാലനം തുടരണം.""",

        "fertilizer": """🌾 **English:** Use balanced NPK fertilizers according to soil test 
recommendations.  
🌐 **മലയാളം:** മണ്ണ് പരിശോധനാഫലങ്ങൾ അനുസരിച്ച് ബാലൻസ് ചെയ്ത 
NPK വളം കൊടുക്കുക.""",

        "home_remedy": """🏡 **English:** Maintain good drainage and healthy irrigation practices.  
🌐 **മലയാളം:** വെള്ളം തടയാതെ ഒഴുകാൻ നല്ല ചാലുകളും ആരോഗ്യകരമായ 
നനൽ രീതികളും പാലിക്കുക."""
    }
}


# --------------------
# Streamlit UI
# --------------------
st.set_page_config(page_title="🌱 AI Farming Assistant", page_icon="🌾", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #f4f9f4;
        padding: 20px;
    }
    .title {
        text-align: center;
        color: #2e7d32;
        font-size: 40px;
        font-weight: bold;
    }
    .subtitle {
        text-align: center;
        font-size: 20px;
        color: #555;
        margin-bottom: 30px;
    }
    .recommend-box {
        background-color: #e8f5e9;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<div class='title'>🌱 AI-Powered Farming Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Kerala Farmers' Digital Companion for Crop Care</div>", unsafe_allow_html=True)

# Layout: Two columns
col1, col2 = st.columns([1, 1])

# Step 1: Upload Image
# Step 1: Upload Image
with col1:
    st.header("📸 Upload Crop Image")
    uploaded_file = st.file_uploader("Upload an image of your crop", type=["jpg", "png", "jpeg"])
    predicted_disease = None

    if uploaded_file is not None:
        # Load and preprocess image for model
        img = image.load_img(uploaded_file, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Show uploaded image (medium size)
        st.image(uploaded_file, caption="🌿 Uploaded Crop Image", use_container_width=False, width=300)

        # Predict disease
        preds = disease_model.predict(img_array)
        predicted_class_idx = np.argmax(preds, axis=1)[0]
        predicted_disease = disease_classes[predicted_class_idx]

        st.success(f"✅ Predicted Crop Disease: **{predicted_disease}**")


# Step 2: Farmer Inputs
with col2:
    st.header("📝 Enter Farm Details")
    with st.form("farmer_input_form"):
        crop_type = st.selectbox("🌾 Crop Type", ["rice", "coconut", "pepper_bell"])
        soil_N = st.number_input("🌿 Soil Nitrogen (N)", value=50)
        soil_P = st.number_input("🌱 Soil Phosphorus (P)", value=30)
        soil_K = st.number_input("🌾 Soil Potassium (K)", value=40)
        soil_pH = st.number_input("⚗️ Soil pH", value=6.5)
        soil_moisture = st.number_input("💧 Soil Moisture %", value=30.0)
        season = st.selectbox("🌦️ Season", ["summer", "monsoon", "winter"])
        rain = st.number_input("🌧️ Rainfall (mm)", value=10.0)
        temp = st.number_input("🌡️ Temperature (°C)", value=28.0)
        humidity = st.number_input("💨 Humidity (%)", value=70.0)

        submitted = st.form_submit_button("🔍 Get Recommendation")

# Step 3: Recommendations
if submitted:
    if predicted_disease is None:
        st.warning("⚠️ Please upload a crop image first to detect disease.")
    else:
        rec = recommendations.get(predicted_disease, recommendations["default"])

        st.markdown("<h2 style='color:#2e7d32;'>🌿 Personalized Farming Recommendation</h2>", unsafe_allow_html=True)
        st.markdown("<div class='recommend-box'>", unsafe_allow_html=True)
        st.write(f"**💊 Medicine:** {rec['medicine']}")
        st.write(f"**🌾 Fertilizer Note:** {rec['fertilizer']}")
        st.write(f"**🏡 Home Remedy:** {rec['home_remedy']}")
        st.markdown("</div>", unsafe_allow_html=True)
