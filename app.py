import streamlit as st
from phi.agent import Agent
from phi.model.google import Gemini
from phi.tools.duckduckgo import DuckDuckGo
from google.generativeai import upload_file, get_file
import google.generativeai as genai

import time
from pathlib import Path
import tempfile
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)
else:
    st.error("❌ GOOGLE_API_KEY is not set in your .env file")
    st.stop()

# Streamlit Page Config
st.set_page_config(
    page_title="Multimodal AI Agent - Video Summarizer",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 VideoMind – AI Insights")
st.subheader("Get instant summaries and key takeaways from any video")

# Initialize AI Agent (cached)
@st.cache_resource
def initialize_agent():
    return Agent(
        name="Video AI Summarizer",
        model=Gemini(id="gemini-2.0-flash-exp"),
        tools=[DuckDuckGo()],
        markdown=True,
    )

multimodal_Agent = initialize_agent()

# File uploader
video_file = st.file_uploader(
    "Upload a video file", 
    type=['mp4', 'mov', 'avi'], 
    help="Upload a video for AI analysis"
)

if video_file:
    # Save video temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_video:
        temp_video.write(video_file.read())
        video_path = temp_video.name

    st.video(video_path, format="video/mp4", start_time=0)

    # User Query
    user_query = st.text_area(
        "What insights are you seeking from the video?",
        placeholder="Example: 'Give me the title and summary of this video.'",
        help="Provide specific questions or insights you want from the video."
    )

    if st.button("🔍 Analyze Video", key="analyze_video_button"):
        if not user_query:
            st.warning("⚠️ Please enter a question or insight to analyze the video.")
        else:
            try:
                with st.spinner("📤 Uploading and processing video..."):
                    processed_video = upload_file(video_path)
                    status_placeholder = st.empty()

                    # Wait until Gemini finishes processing
                    while processed_video.state.name == "PROCESSING":
                        status_placeholder.info("⏳ Gemini is still processing the video... Please wait.")
                        time.sleep(3)
                        processed_video = get_file(processed_video.name)

                status_placeholder.success("✅ Video processed successfully!")

                # Prompt for analysis
                analysis_prompt = f"""
                Analyze the uploaded video for content and context.
                Answer this query using video insights + web research if needed:
                {user_query}

                Respond clearly, user-friendly, and structured.
                """

                with st.spinner("🤖 AI Agent is analyzing the video..."):
                    response = multimodal_Agent.run(
                        analysis_prompt, 
                        videos=[processed_video]
                    )

                # Show result
                st.subheader("📊 Analysis Result")
                st.markdown(response.content)

            except Exception as error:
                st.error(f"❌ An error occurred during analysis: {error}")
            finally:
                Path(video_path).unlink(missing_ok=True)

else:
    st.info("📥 Upload a video file to begin analysis.")

# Customize text area height
st.markdown(
    """
    <style>
    .stTextArea textarea {
        height: 100px;
    }
    </style>
    """,
    unsafe_allow_html=True
)
