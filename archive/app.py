import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report
import numpy as np 

# --------------------------
# Load model and vectorizer
# --------------------------
model = joblib.load('news_classifier.pkl')
vectorizer = joblib.load('vectorizer.pkl')
test_df = pd.read_csv('test_predictions.csv')

# --------------------------
# Page configuration
# --------------------------
st.set_page_config(
    page_title="News Classifier Pro",
    page_icon="📰",
    layout="wide"
)

# --------------------------
# Custom CSS for enhanced UI - Off-white Neumorphism & White Text Area (FIXED)
# --------------------------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    html, body, .stApp {
        font-family: 'Poppins', sans-serif;
        background: #f0f2f5; /* Off-white Neumorphism base */
        color: #333d4e; /* Darker text for contrast */
        margin: 0;
        padding: 0;
    }

    /* General Neumorphism style for containers */
    .st-emotion-cache-1y46j9p, /* Plot container */
    .st-emotion-cache-z5fcl4, /* Main block container */
    .st-emotion-cache-1pxx5pb { /* Target for st.info/warning */
        background: #f0f2f5; /* Match base background */
        border-radius: 20px;
        box-shadow: 8px 8px 16px #d9dce0, -8px -8px 16px #ffffff; /* Light neumorphic shadow */
        padding: 25px 30px;
        margin-bottom: 25px;
        border: none;
    }

    /* Header styling - Gradient with light shadows */
    .header-container {
        background: linear-gradient(145deg, #6c5ce7, #a29bfe); /* Deep purple gradient */
        padding: 40px;
        border-radius: 25px;
        margin-bottom: 40px;
        box-shadow: 10px 10px 20px rgba(0, 0, 0, 0.1), -10px -10px 20px rgba(255, 255, 255, 0.7); /* Softer shadow for light theme */
        color: white;
        text-align: center;
    }
    .header-container h1 {
        color: white !important;
        font-weight: 700;
        font-size: 3.2em;
        letter-spacing: 1.5px;
        margin-bottom: 10px;
        text-shadow: 2px 2px 5px rgba(0,0,0,0.2);
    }
    .header-container p {
        color: #e0e0e0 !important;
        font-size: 1.1em;
        font-weight: 300;
        opacity: 0.9;
    }

    /* Subheader styling */
    h2, h3 {
        color: #333d4e; /* Dark text */
        font-weight: 600;
        margin-top: 35px;
        margin-bottom: 25px;
        border-bottom: 2px solid #e0e5ec; /* Subtle light underline */
        padding-bottom: 8px;
        font-size: 1.8em;
    }
    h3 {
        font-size: 1.5em;
    }

    /* Text area styling - WHITE BOX, DARK TEXT (FIXED) */
    .stTextArea label {
        font-size: 1.15em;
        font-weight: 600;
        color: #333d4e; /* Dark label text */
        margin-bottom: 10px;
    }
    
    /* Target the container that holds the textarea */
    .stTextArea > div {
        background: #ffffff; /* Explicitly set this parent container background to white */
        border-radius: 15px;
        box-shadow: inset 5px 5px 10px #e0e5ec, inset -5px -5px 10px #ffffff; /* Deep inset shadow */
        border: 1px solid #ced4da; /* Slight border */
        overflow: hidden; /* Hide any potential overflow from scrollbar remnants */
    }

    .stTextArea textarea {
        min-height: 220px; 
        padding: 20px;
        font-size: 1.05em;
        background-color: #ffffff; /* Pure white background for text area content */
        color: #333d4e; /* Dark text inside */
        border-radius: 15px; /* Apply to textarea itself for consistency */
        border: none; /* Remove inner border */
        box-shadow: none; /* Remove inner box-shadow, parent div handles it */
    }
    .stTextArea textarea:focus {
        box-shadow: none; /* No inner shadow, parent div handles it */
        outline: none;
        border-color: #6c5ce7; /* Border color for focus */
    }
    /* Placeholder text color */
    .stTextArea textarea::placeholder {
        color: #8c929a; /* Grey placeholder */
        opacity: 0.8;
    }

    /* Prediction Button Styling - Light Neumorphism */
    div.stButton > button:first-child {
        background: #6c5ce7; /* Dark purple */
        color: white;
        font-size: 1.2em;
        font-weight: bold;
        padding: 15px 40px;
        border-radius: 30px; 
        border: none;
        width: auto; /* Allow button to size naturally */
        min-width: 180px;
        transition: all 0.3s ease;
        box-shadow: 6px 6px 12px #d9dce0, -6px -6px 12px #ffffff; /* Light neumorphic shadow */
        cursor: pointer;
    }
    div.stButton > button:first-child:hover {
        background: #a29bfe; /* Lighter purple on hover */
        transform: translateY(-3px);
        box-shadow: 8px 8px 16px #d9dce0, -8px -8px 16px #ffffff;
    }
    div.stButton > button:first-child:active {
        background: #5a4cb3; /* Even darker on active */
        transform: translateY(0);
        box-shadow: inset 4px 4px 10px #d9dce0, inset -4px -4px 10px #ffffff; /* Inset shadow for press effect */
    }

    /* Prediction Card Styling - Light Neumorphism */
    .prediction-card {
        background: #f0f2f5;
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        margin-top: 30px;
        margin-bottom: 30px;
        box-shadow: 8px 8px 16px #d9dce0, -8px -8px 16px #ffffff;
        border: none;
    }
    .prediction-card h2 {
        color: #2ecc71 !important; /* Vibrant green */
        font-size: 2.5em;
        font-weight: 700;
        margin: 0;
        border-bottom: none;
    }
    .prediction-card b {
        color: #27ae60; 
    }

    /* Warning / Info message styling - Light Neumorphism */
    .st-emotion-cache-1pxx5pb { 
        background: #f0f2f5;
        border-radius: 15px;
        box-shadow: inset 3px 3px 7px #d9dce0, inset -3px -3px 7px #ffffff; /* Inset for warning/info */
        padding: 15px;
        font-weight: 500;
    }
    
    .st-emotion-cache-1pxx5pb.st-dg { /* Warning */
        border-left: 5px solid #e67e22; /* Orange */
        color: #e67e22;
    }
    .st-emotion-cache-1pxx5pb.st-bd { /* Info */
        border-left: 5px solid #3498db; /* Blue */
        color: #3498db;
    }

    /* Separator line */
    hr {
        border-top: 3px solid #e0e5ec;
        margin-top: 50px;
        margin-bottom: 50px;
        border-radius: 5px;
    }

    /* Accuracy Card Section - Linked to Graph */
    .accuracy-card-section {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 30px; 
        margin-bottom: 40px;
        flex-wrap: wrap; 
    }

    .accuracy-card {
        background: linear-gradient(145deg, #1abc9c, #2ecc71); /* Teal to Emerald Green */
        padding: 30px 40px;
        border-radius: 20px;
        text-align: center;
        box-shadow: 8px 8px 16px #d9dce0, -8px -8px 16px #ffffff; /* Light neumorphic shadow */
        width: 300px;
        min-height: 150px; 
        display: flex;
        flex-direction: column;
        justify-content: center;
        color: white;
    }
    .accuracy-card h3 {
        margin: 0;
        font-size: 1.4em;
        color: white;
        border-bottom: none;
        padding-bottom: 0;
        margin-bottom: 10px;
    }
    .accuracy-card h1 {
        margin: 5px 0 0 0;
        font-size: 3.8em;
        font-weight: 700;
        color: white;
        letter-spacing: 1px;
        text-shadow: 2px 2px 5px rgba(0,0,0,0.2);
    }
    
    /* Connection arrow */
    .arrow-icon {
        font-size: 4em;
        color: #333d4e; /* Dark text for light theme */
        text-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    /* Specific styling for the second card in accuracy section */
    .accuracy-card.secondary {
        background: linear-gradient(145deg, #f39c12, #e67e22); /* Orange gradient */
    }

    /* Button alignment - MOVED TO LEFT */
    .st-emotion-cache-1j008u0.e1f1d6z30 { 
        display: flex;
        justify-content: flex-start; /* Align to start (left) */
        margin-top: 40px;
        margin-bottom: 40px;
    }

    /* Adjustments for plot styling */
    .st-emotion-cache-1y46j9p {
        padding: 30px; /* More padding for plots */
    }

    /* Matplotlib text color to match light theme */
    .stPlotlyChart {
        color: #333d4e; /* Ensure plotly text is dark */
    }

    </style>
""", unsafe_allow_html=True)

# --------------------------
# Header with gradient (now using a custom div for styling)
# --------------------------
st.markdown("""
    <div class="header-container">
    <h1>📰 News Article Classification Pro</h1>
    <p>A sophisticated AI tool for precise news categorization into Business, Technology, Sports, Politics, and Entertainment.</p>
    </div>
""", unsafe_allow_html=True)

# --------------------------
# Input Section
# --------------------------
st.subheader("✍️ Enter Your News Article for Classification")
user_input = st.text_area(
    "Paste your text here for instant classification:", 
    height=250, 
    value="", 
    max_chars=None,
    placeholder="e.g., 'Google unveils its latest AI-powered smartphone with advanced camera features and a new operating system. This development is expected to significantly impact the mobile technology market and increase competition among leading tech giants.'"
)

# --------------------------
# Prediction Button 
# --------------------------
# Removed columns to allow the button to align left by default from CSS
if st.button("Classify Article"):
    if user_input.strip() != "":
        user_vec = vectorizer.transform([user_input])
        pred = model.predict(user_vec)[0]

        # Prediction card
        st.markdown(f"""
            <div class='prediction-card'>
                <h2>Predicted Category: <b>{pred.upper()}</b></h2>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("⚠️ Please enter text into the box above to classify your article.")

st.write("---")

# --------------------------
# Accuracy Card Section - Linked to Graph
# --------------------------
accuracy = (test_df['true_label'] == test_df['pred_label']).mean() * 100  # in %

st.subheader("📊 Model Performance Overview")

st.markdown(f"""
<div class="accuracy-card-section">
    <div class="accuracy-card">
        <h3>Overall Accuracy</h3>
        <h1>{accuracy:.2f}%</h1>
    </div>
    <span class="arrow-icon">➡️</span>
    <div class="accuracy-card secondary">
        <h3>Categorical Breakdown Below</h3>
        <p style='color:white; font-size:1.1em; margin-top:15px; font-weight:300;'>See how well the model predicts each news category in the chart below.</p>
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------
# Performance Metrics Graph (Professional & Intuitive with "Rare / Other Categories")
# --------------------------
# Simplified graph title for non-technical audience
st.subheader("💡 How Well Our Model Predicts Each News Category")
st.info("This chart shows the prediction confidence for each news category. A higher percentage means the model is better at identifying that type of news. Categories rarely seen or predicted are grouped as 'Rare / Other Categories'.")

# Classification report
report_dict = classification_report(
    test_df['true_label'], 
    test_df['pred_label'], 
    output_dict=True,
    zero_division=0 
)
report_df = pd.DataFrame(report_dict).transpose()

# Extract F1-scores for the actual classes
f1_df = report_df.loc[report_df.index.isin(model.classes_), 'f1-score']

# Separate positive and zero-value categories
f1_positive = f1_df[f1_df > 0].copy()
f1_zero = f1_df[f1_df == 0].copy()

# Combine zero-value categories into "Rare / Other Categories"
if not f1_zero.empty:
    f1_combined = pd.concat([f1_positive, pd.Series([0.001], index=["Rare / Other Categories"])])
else:
    f1_combined = f1_positive.copy()

# Convert to percentage
f1_percent = f1_combined * 100

# Sort for better visualization
f1_percent = f1_percent.sort_values(ascending=True)

# Plot horizontal bar chart with a professional, dynamic color scheme
fig, ax = plt.subplots(figsize=(12,7))

if "Rare / Other Categories" in f1_percent.index:
    colors = sns.color_palette("viridis", n_colors=len(f1_positive))
    rare_color = "#e74c3c" # A distinct, vibrant red for rare
    
    plot_colors = []
    color_idx = 0
    for category in f1_percent.index:
        if category == "Rare / Other Categories":
            plot_colors.append(rare_color)
        else:
            plot_colors.append(colors[color_idx])
            color_idx += 1
else:
    plot_colors = sns.color_palette("viridis", n_colors=len(f1_percent))

bars = ax.barh(f1_percent.index, f1_percent.values, color=plot_colors, edgecolor="#aab0b9", linewidth=0.8) # Lighter edge

# Add percentage labels on bars
for bar in bars:
    width = bar.get_width()
    label_x_pos = width + 1.5 if width > 0.1 else 0.5 
    ax.text(label_x_pos, bar.get_y() + bar.get_height()/2,
            f'{width:.1f}%', ha='left', va='center', fontweight='bold', color='#333d4e', fontsize=11) # Dark labels

# Style & labels
ax.set_xlabel("Prediction Confidence (%)", fontsize=14, labelpad=15, color='#333d4e') # Dark xlabel
ax.set_ylabel("News Category", fontsize=14, labelpad=15, color='#333d4e') # Dark ylabel
ax.set_xlim(0, 100)
# Simplified title
ax.set_title("How Accurately Our Model Predicts Each News Category", fontsize=20, pad=25, color='#333d4e', fontweight='bold') 
ax.tick_params(axis='x', labelsize=12, colors='#566573') # Darker x-ticks
ax.tick_params(axis='y', labelsize=13, colors='#566573') # Darker y-ticks
ax.xaxis.grid(True, linestyle='--', alpha=0.6, color='#e0e5ec') # Lighter grid
ax.set_axisbelow(True) 
ax.set_facecolor("#f0f2f5") # Match plot background to neumorphic base
fig.patch.set_facecolor("#f0f2f5") # Match figure background to neumorphic base

sns.despine(fig=fig, top=True, right=True) 
plt.tight_layout()
st.pyplot(fig)