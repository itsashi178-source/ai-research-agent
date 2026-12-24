"""The web page. Run by Streamlit Cloud."""
import os

# Turn off CrewAI's telemetry and tracing messages (must come before the import)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

import streamlit as st

from agent import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.write("Enter a topic and the agent will search the web and write a report.")

try:
    api_key = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("GROQ_API_KEY is missing. Add it in your app's Settings → Secrets.")
    st.stop()

topic = st.text_input("Research topic", placeholder="e.g. Solar energy in Pakistan")

if st.button("Generate report", type="primary"):
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.spinner("Researching... this can take a minute or two."):
            try:
                st.session_state.report = run_research(topic.strip(), api_key)
            except Exception as error:
                st.session_state.pop("report", None)
                st.error(f"Something went wrong: {error}")
                st.info("If it mentions a rate limit, wait a minute and try again.")

# session_state keeps the report on screen after clicking Download
if "report" in st.session_state:
    st.markdown(st.session_state.report)
    st.download_button("Download report", st.session_state.report, "report.md")
