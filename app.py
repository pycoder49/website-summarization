from langchain_classic.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_classic.chains.summarize import load_summarize_chain

import streamlit as st
import validators
import yt_dlp

# steamlit page config
st.set_page_config(page_title="Summarize any website or YouTube video", page_icon=":books:")
st.title("Summarize any website or YouTube video! :books:")
st.subheader("Summarize URL")

# setting up the side bar
with st.sidebar:
    groq_api_key = st.text_input("Enter your Groq API Key", type="password")

url = st.text_input("URL", label_visibility="collapsed")

if st.button("Summarize"):
    if not groq_api_key:
        st.error("Please enter your Groq API Key in the sidebar!")
        st.stop()

    # validating the url
    if not validators.url(url):
        st.error("Please enter a valid URL!")
        st.stop()
    
    # setting up the llm
    llm = ChatGroq(
        api_key=groq_api_key,
        model="llama-3.3-70b-versatile"
    )
    prompt_template = """
        Summarize the following content in a concise manner:
        {content}
    """.strip()
    prompt = PromptTemplate(
        input_variables=["content"],
        template=prompt_template,
    )

    final_prompt = """
        Provide a summary for the following summaries:
        {summaries}
    """.strip()
    final_prompt_template = PromptTemplate(
        input_variables=["summaries"],
        template=final_prompt,
    )
    
    # summarizing content after verifying all checks
    try:
        with st.spinner("Summarizing content..."):
            if "youtube.com" in url or "youtu.be" in url:
                loader = YoutubeLoader.from_youtube_url(url, add_video_info=True)
            else:
                loader = UnstructuredURLLoader(urls=[url], ssl_verify=False)
            documents = loader.load()

            # creating chain for summarization
            summarization_chain = load_summarize_chain(
                llm,
                chain_type="map_reduce",
                map_prompt=prompt,
                combine_prompt=final_prompt_template,
                verbose=True,
            )
            summary = summarization_chain.run(documents)
            st.success(summary)
            
    except Exception as e:
        st.exception(e)
