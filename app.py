import streamlit as st
import math
import pandas as pd

# Set page configuration
st.set_page_config(page_title="LLM Sampling Dashboard", page_icon="🐱", layout="wide")

# App title and setup
st.title("🐱 LLM Next-Token Sampling Dashboard")
st.markdown("""
This dashboard simulates how a Large Language Model selects the next word to complete the sentence: 
**"The cat sat on the..."**
""")

# 1. Setup Data: Vocabulary and Raw Logits (Messy Scores)
token_logits = {
    "mat": 3.5,
    "couch": 2.8,
    "floor": 2.0,
    "laptop": 1.2,
    "banana": -1.0
}

# 2. Sidebar Configurations
st.sidebar.header("🕹️ Sampling Configurations")

temperature = st.sidebar.slider(
    "Temperature (T)", 
    min_value=0.1, 
    max_value=3.0, 
    value=1.0, 
    step=0.1,
    help="Higher values make output more random; lower values make it more predictable."
)

top_k = st.sidebar.slider(
    "Top-K", 
    min_value=1, 
    max_value=len(token_logits), 
    value=len(token_logits), 
    step=1,
    help="Limits choices to the top N most probable tokens."
)

top_p = st.sidebar.slider(
    "Top-P (Nucleus)", 
    min_value=0.1, 
    max_value=1.0, 
    value=1.0, 
    step=0.05,
    help="Limits choices to a cumulative probability threshold."
)

# 3. Processing Pipeline
# Step A: Apply Temperature
scaled_logits = {token: logit / temperature for token, logit in token_logits.items()}

# Step B: Compute Softmax (with Numerical Stability)
max_logit = max(scaled_logits.values())
exps = {token: math.exp(logit - max_logit) for token, logit in scaled_logits.items()}
sum_exps = sum(exps.values())
probabilities = {token: exp / sum_exps for token, exp in exps.items()}

# Step C: Convert to List and Sort Descending
sorted_tokens = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)

# Step D: Apply Top-K Filtering
top_k_tokens = sorted_tokens[:top_k]
top_k_set = set(t[0] for t in top_k_tokens)

# Step E: Apply Top-P Filtering
filtered_tokens = []
cum_prob = 0.0
for token, prob in top_k_tokens:
    filtered_tokens.append((token, prob))
    cum_prob += prob
    if cum_prob >= top_p:
        break
filtered_set = set(t[0] for t in filtered_tokens)

# Step F: Renormalize Remaining Probabilities
sum_kept_probs = sum(prob for _, prob in filtered_tokens)
final_distribution = {}
for token, prob in filtered_tokens:
    final_distribution[token] = prob / sum_kept_probs if sum_kept_probs > 0 else 0.0

# 4. Build Dashboard Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Token Selection Status")
    
    # Build display dataframe
    display_data = []
    for token, original_logit in token_logits.items():
        # Determine status
        if token in filtered_set:
            status = "✅ Kept"
            final_p = f"{final_distribution[token] * 100:.2f}%"
        elif token in top_k_set:
            status = "❌ Dropped by Top-P"
            final_p = "0.00%"
        else:
            status = "❌ Dropped by Top-K"
            final_p = "0.00%"
            
        display_data.append({
            "Token": token,
            "Raw Logit": original_logit,
            "Raw Probability": f"{probabilities[token] * 100:.2f}%",
            "Filter Status": status,
            "Final Probability": final_p
        })
        
    df = pd.DataFrame(display_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

with col2:
    st.subheader("📈 Final Probabilities Chart")
    if final_distribution:
        chart_data = pd.DataFrame({
            "Token": list(final_distribution.keys()),
            "Probability": list(final_distribution.values())
        })
        st.bar_chart(data=chart_data, x="Token", y="Probability", use_container_width=True)
    else:
        st.warning("No tokens survived the current filter criteria!")

st.divider()
st.markdown("### How to test this:")
st.write("1. Set **Temperature** to `0.1`. Notice how 'mat' consumes almost 100% of the probability.")
st.write("2. Set **Temperature** to `3.0`. Notice how the probabilities flatten out, making 'banana' a viable choice.")
st.write("3. Lower the **Top-K** or **Top-P** sliders to watch tokens actively transition into 'Dropped' status in the table.")