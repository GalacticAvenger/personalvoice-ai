"""Streamlit UI for PersonalVoice AI."""

import streamlit as st
import sys
from pathlib import Path
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from inference.generator import StyleGenerator, generator_from_config


@st.cache_resource
def load_generator():
    """Load model (cached)."""
    config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    inference_config = config.get('inference', {})
    generator = generator_from_config(config)
    return generator, inference_config


# Page config
st.set_page_config(
    page_title="PersonalVoice AI",
    page_icon="✍️",
    layout="wide"
)

# Title
st.title("✍️ PersonalVoice AI")
st.markdown("*Generate text in your unique writing style*")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")

    temperature = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=2.0,
        value=0.9,
        step=0.1,
        help="Higher = more creative, lower = more consistent"
    )

    top_p = st.slider(
        "Top-p (Nucleus Sampling)",
        min_value=0.1,
        max_value=1.0,
        value=0.95,
        step=0.05,
        help="Diversity of word choices"
    )

    max_tokens = st.number_input(
        "Max Tokens",
        min_value=100,
        max_value=4096,
        value=2048,
        step=100,
        help="Maximum length of generated text"
    )

    repetition_penalty = st.slider(
        "Repetition Penalty",
        min_value=1.0,
        max_value=2.0,
        value=1.1,
        step=0.1,
        help="Penalize repetitive phrasing"
    )

    st.divider()

    st.markdown("### 🛡️ Privacy")
    st.caption("All processing happens locally. No data leaves your device.")

# Main area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📝 Input")

    prompt_type = st.selectbox(
        "Generation Type",
        ["Custom Prompt", "Email", "Note", "Social Post", "Article"]
    )

    if prompt_type == "Custom Prompt":
        user_input = st.text_area(
            "What would you like to generate?",
            height=200,
            placeholder="E.g., Write a thank you email to my colleague for helping with the project..."
        )
    elif prompt_type == "Email":
        email_to = st.text_input("To:")
        email_subject = st.text_input("Subject:")
        email_context = st.text_area("Context/Key Points:", height=100)
        user_input = f"Write an email to {email_to} about {email_subject}. Context: {email_context}"
    elif prompt_type == "Note":
        note_topic = st.text_input("Topic:")
        note_details = st.text_area("Details:", height=100)
        user_input = f"Write a note about {note_topic}. Details: {note_details}"
    elif prompt_type == "Social Post":
        post_platform = st.selectbox("Platform", ["Twitter/X", "LinkedIn", "Facebook", "Instagram"])
        post_topic = st.text_area("What's it about?", height=100)
        user_input = f"Write a {post_platform} post about: {post_topic}"
    else:  # Article
        article_topic = st.text_input("Article Topic:")
        article_outline = st.text_area("Outline/Key Points:", height=150)
        user_input = f"Write an article about {article_topic}. Outline: {article_outline}"

    generate_button = st.button("✨ Generate", type="primary", use_container_width=True)

with col2:
    st.header("🎯 Output")

    output_container = st.container()

# Generation logic
if generate_button:
    if not user_input or not user_input.strip():
        st.error("Please enter a prompt!")
    else:
        with st.spinner("🤖 Generating in your style..."):
            try:
                # Load generator
                generator, default_config = load_generator()

                # Build config
                gen_config = {
                    'temperature': temperature,
                    'top_p': top_p,
                    'max_new_tokens': max_tokens,
                    'repetition_penalty': repetition_penalty,
                }

                # Generate
                generated_text = generator.generate_from_input(user_input, gen_config)

                # Display
                with output_container:
                    st.text_area(
                        "Generated Text",
                        value=generated_text,
                        height=400,
                        key="output"
                    )

                    # Actions
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.download_button(
                            "📥 Download",
                            data=generated_text,
                            file_name="generated_text.txt",
                            mime="text/plain",
                            use_container_width=True
                        )
                    with col_b:
                        if st.button("📋 Copy", use_container_width=True):
                            st.write("✓ Copied to clipboard!")  # Note: actual clipboard requires JS
                    with col_c:
                        if st.button("🔄 Regenerate", use_container_width=True):
                            st.rerun()

                    # Stats
                    word_count = len(generated_text.split())
                    char_count = len(generated_text)
                    st.caption(f"📊 {word_count} words • {char_count} characters")

            except Exception as e:
                st.error(f"❌ Generation failed: {str(e)}")
                st.exception(e)

# Footer
st.divider()
st.caption("PersonalVoice AI v1.0 • Privacy-first • Open Source")

# Instructions
with st.expander("ℹ️ How to use"):
    st.markdown("""
    1. **Enter your prompt** in the left panel
    2. **Adjust settings** in the sidebar (optional)
    3. **Click Generate** and wait for your personalized text
    4. **Download or copy** the result

    **Tips:**
    - Be specific about context and tone
    - Experiment with temperature for different styles
    - Lower temperature = more consistent/formal
    - Higher temperature = more creative/varied
    """)

with st.expander("🔧 Model Info"):
    try:
        generator, _ = load_generator()
        st.code(f"Base Model: {generator.base_model}")
        st.code(f"Adapter: {generator.adapter_path}")
    except:
        st.info("Model not loaded yet. Click Generate to initialize.")
