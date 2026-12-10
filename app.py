
import os
import streamlit as st
import pandas as pd

from modules.document_processor import extract_text
from modules.text_splitter import split_documents
from modules.vector_store import create_vector_store
from modules.rag_chain import stream_answer
from modules.summarizer import summarise_documents
from modules.sentiment_intent import analyse_document


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="IntelliAssist AI",
    layout="wide"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "vector_store": None,
    "messages": [],
    "document_names": [],
    "extracted_data": [],
    "summary": None,
    "analysis_results": {}
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

def clear_all_documents():
    st.session_state.vector_store = None
    st.session_state.messages = []
    st.session_state.document_names = []
    st.session_state.extracted_data = []
    st.session_state.summary = None
    st.session_state.analysis_results = {}

    # Reset the file uploader
    st.session_state.uploader_version += 1

if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0
# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

/* Document summary panel */
.st-key-summary_panel {
    background-color: #EAF0FA;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 18px;
}

/* Chatbot panel */
.st-key-chat_panel {
    background-color: transparent;
    padding: 18px;
    border-radius: 12px;
}

/* Document analysis panel */
.st-key-analysis_panel {
    background-color: #F1F2F5;
    padding: 18px;
    border-radius: 12px;
}

/* Ensure readable text in all panels */
.st-key-summary_panel,
.st-key-chat_panel,
.st-key-analysis_panel {
    color: #20242B !important;
}


/* Headings */
.st-key-summary_panel h1,
.st-key-summary_panel h2,
.st-key-summary_panel h3,
.st-key-summary_panel p,
.st-key-summary_panel label,
.st-key-chat_panel h1,
.st-key-chat_panel h2,
.st-key-chat_panel h3,
.st-key-chat_panel p,
.st-key-chat_panel label,
.st-key-analysis_panel h1,
.st-key-analysis_panel h2,
.st-key-analysis_panel h3,
.st-key-analysis_panel p,
.st-key-analysis_panel label {
    color: #20242B !important;
}

/* General headings */
h1, h2, h3 {
    font-weight: 600;
}

/* General spacing */
.block-container {
    padding-top: 2rem;
}

/* Vertical divider between centre and right sections */
.st-key-analysis_panel {
    border-left: 1px solid #B8BEC8;
    border-radius: 0;
    padding-left: 22px;
}

/* Make captions readable */
.st-key-summary_panel .stCaption,
.st-key-chat_panel .stCaption,
.st-key-analysis_panel .stCaption {
    color: #454B55 !important;
}

/* Make the three information messages white */
.st-key-summary_panel [data-testid="stAlert"] p,
.st-key-chat_panel [data-testid="stAlert"] p,
.st-key-analysis_panel [data-testid="stAlert"] p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
/* Make the Generate Summary button text white */
.st-key-summary_panel button {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
/* Make the Analyze Documents button text white */
.st-key-analysis_panel button {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
/* Apply Verdana throughout the application without overriding icons */

/* Apply Verdana throughout the application without overriding icons */
.stApp {
    font-family: Verdana, sans-serif !important;
}

.stApp p,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp label,
.stApp button,
.stApp input,
.stApp textarea,
.stApp li,
.stApp span {
    font-family: Verdana, sans-serif;
}

/* Preserve Streamlit icon fonts */
.material-icons,
.material-symbols-rounded,
[data-testid="stIconMaterial"] {
    font-family: "Material Symbols Rounded" !important;
}

/* ==========================================
   CHAT INPUT - WHITE TYPED TEXT
   ========================================== */

[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF !important;
    font-family: Verdana, sans-serif !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 0.75 !important;
}

/* ==========================================
   AI RESPONSES - DARK GREEN TEXT
   ========================================== */

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
[data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
[data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
[data-testid="stMarkdownContainer"] li,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
[data-testid="stMarkdownContainer"] span,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
[data-testid="stMarkdownContainer"] strong,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
[data-testid="stMarkdownContainer"] em {
    color: #14532D !important;
    -webkit-text-fill-color: #14532D !important;
    font-family: Verdana, sans-serif !important;
}
/* Chatbot heading and description */
.st-key-chat_panel h3,
.st-key-chat_panel p {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("IntelliAssist AI")
st.subheader("Document AI Assistant")

st.write(
    "Upload, summarise, analyse and interact with your documents."
)

st.divider()


# --------------------------------------------------
# LEFT SECTION: DOCUMENT MANAGER
# --------------------------------------------------

with st.sidebar:

    st.header("Document Manager")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        key=f"document_uploader_{st.session_state.uploader_version}"
    )

    if uploaded_files:

        st.write("Selected documents:")

        for file in uploaded_files:
            st.write(file.name)

    if st.button("Process Documents", use_container_width=True):

        if not uploaded_files:

            st.warning("Please upload at least one document.")

        else:

            try:

                with st.spinner("Processing your documents..."):

                    extracted_data = []

                    for uploaded_file in uploaded_files:

                        extracted_data.extend(
                            extract_text(uploaded_file)
                        )

                    chunks = split_documents(extracted_data)

                    if not chunks:
                        raise ValueError(
                            "No readable text was found in the uploaded documents."
                        )

                    new_vector_store = create_vector_store(chunks)

                    st.session_state.vector_store = new_vector_store
                    st.session_state.extracted_data = extracted_data

                    st.session_state.document_names = [
                        file.name for file in uploaded_files
                    ]

                    st.session_state.messages = []
                    st.session_state.summary = None
                    st.session_state.analysis_results = {}

                st.success("Processing Successful!")

            except Exception as exc:

                st.error(f"Document processing failed: {exc}")

    st.divider()

    if st.session_state.vector_store is not None:

        st.success("Knowledge bank ready!")

        st.write("**Processed documents:**")

        for name in st.session_state.document_names:
            st.write(name)

        if st.button("Clear conversation", use_container_width=True):

            st.session_state.messages = []
            st.rerun()
        st.button(
    "Clear All Documents",
    use_container_width=True,
    on_click=clear_all_documents
)

# --------------------------------------------------
# MAIN LAYOUT
# --------------------------------------------------

centre, right = st.columns(
    [2.2, 1],
    gap="large"
)


# ==================================================
# CENTRE SECTION
# ==================================================

with centre:

    # ----------------------------------------------
    # DOCUMENT SUMMARY
    # ----------------------------------------------

    with st.container(key="summary_panel"):

        st.markdown("### Summarise Documents")

        st.write(
            "Generate a structured summary of your uploaded documents."
        )

        if st.session_state.vector_store is None:

            st.info(
                "Upload and process documents to enable summarisation."
            )

        else:

            if st.button("Generate Summary", use_container_width=True):

                try:

                    with st.spinner("Generating document summary..."):

                        st.session_state.summary = summarise_documents(
                            st.session_state.extracted_data
                        )

                except Exception as exc:

                    st.error(f"Summary generation failed: {exc}")

            if st.session_state.summary:

                st.markdown("#### Document Summary")
                st.markdown(st.session_state.summary)


    # ----------------------------------------------
    # DOCUMENT CHATBOT
    # ----------------------------------------------

    with st.container(key="chat_panel"):

        st.markdown("### Ask about your documents!")

        st.write(
            "Ask questions and receive answers based on your uploaded documents."
        )

        if st.session_state.vector_store is None:

            st.info(
                "Upload and process documents using the sidebar "
                "to begin asking questions."
            )

        else:

            # Display conversation history
            for message in st.session_state.messages:

                with st.chat_message(message["role"]):

                    st.markdown(message["content"])

                    if (
                        message["role"] == "assistant"
                        and message.get("sources")
                    ):

                        with st.expander("View Sources"):

                            for source in message["sources"]:

                                page = source.get("page")

                                page_info = (
                                    f"Page {page}"
                                    if page is not None
                                    else "Page information unavailable"
                                )

                                st.write(
                                    f"[{source['citation']}] "
                                    f"{source['source']} — {page_info}"
                                )

            # Chat input
            question = st.chat_input(
                "Ask a question about your documents..."
            )

            if question:

                st.session_state.messages.append({
                    "role": "user",
                    "content": question
                })

                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):

                    try:

                        with st.spinner("IntelliAssist is thinking..."):

                            chat_history = st.session_state.messages[:-1]

                            response_stream, sources = stream_answer(
                                question,
                                st.session_state.vector_store,
                                chat_history=chat_history
                            )

                            answer = st.write_stream(response_stream)

                        if sources:

                            with st.expander("View Sources"):

                                for source in sources:

                                    page = source.get("page")

                                    page_info = (
                                        f"Page {page}"
                                        if page is not None
                                        else "Page information unavailable"
                                    )

                                    st.write(
                                        f"[{source['citation']}] "
                                        f"{source['source']} — {page_info}"
                                    )

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })

                    except Exception as exc:

                        error_message = (
                            f"Sorry, something went wrong: {exc}"
                        )

                        st.error(error_message)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": error_message,
                            "sources": []
                        })


# ==================================================
# RIGHT SECTION: DOCUMENT ANALYSIS
# ==================================================

with right:

    with st.container(key="analysis_panel"):

        st.markdown("### Document Analysis")

        st.write(
            "Analyse the sentiment and communicative intent "
            "of your uploaded documents."
        )

        if not st.session_state.extracted_data:

            st.info(
                "Upload and process documents to enable analysis."
            )

        else:

            # --------------------------------------
            # SELECT ANALYSIS SCOPE
            # --------------------------------------

            st.markdown("#### Analysis Scope")

            analysis_options = (
                ["All Documents"]
                + st.session_state.document_names
            )

            selected_document = st.selectbox(
                "Select documents to analyse",
                analysis_options
            )

            if st.button("Analyse Documents", use_container_width=True):

                try:

                    # Analyse all documents collectively
                    if selected_document == "All Documents":

                        selected_data = st.session_state.extracted_data

                    # Analyse an individual document
                    else:

                        selected_data = [
                            item
                            for item in st.session_state.extracted_data
                            if os.path.basename(
                                item.get("source", "").replace("\\", "/")
                            ) == selected_document
                        ]

                    if not selected_data:

                        raise ValueError(
                            "No content was found for the selected document."
                        )

                    document_text = "\n\n".join(
                        item.get("content", "")
                        for item in selected_data
                        if item.get("content", "").strip()
                    )

                    if not document_text.strip():

                        raise ValueError(
                            "No readable text was found."
                        )

                    with st.spinner("Analysing document content..."):

                        results = analyse_document(document_text)

                    st.session_state.analysis_results[
                        selected_document
                    ] = results

                except Exception as exc:

                    st.error(f"Analysis failed: {exc}")


            # --------------------------------------
            # DISPLAY ANALYSIS RESULTS
            # --------------------------------------

            if selected_document in st.session_state.analysis_results:

                results = st.session_state.analysis_results[
                    selected_document
                ]

                sentiment = results["sentiment"]
                intent = results["intent"]

                st.divider()

                # SENTIMENT ANALYSIS
                st.markdown("#### Sentiment Analysis")

                st.markdown(
                    f"**Overall Sentiment: {sentiment['sentiment']}**"
                )

                st.write(
                    f"Compound Score: {sentiment['compound']:.4f}"
                )

                st.write("Sentiment Distribution")

                sentiment_data = pd.DataFrame({
                    "Sentiment": [
                        "Positive",
                        "Negative",
                        "Neutral"
                    ],
                    "Percentage": [
                        sentiment["positive"] * 100,
                        sentiment["negative"] * 100,
                        sentiment["neutral"] * 100
                    ]
                })

                sentiment_data = sentiment_data.set_index("Sentiment")

                st.bar_chart(
                    sentiment_data,
                    y="Percentage"
                )

                st.caption(
                    "Scores represent the proportion of positive, "
                    "negative and neutral language detected by VADER."
                )

                st.divider()

                # INTENT ANALYSIS
                st.markdown("#### Intent Analysis")

                st.markdown(
                    f"**Dominant Intent: {intent['dominant_intent']}**"
                )

                st.write("Intent Keyword Matches")

                intent_scores = intent["intent_scores"]

                sorted_intents = sorted(
                    intent_scores.items(),
                    key=lambda item: item[1],
                    reverse=True
                )

                for intent_name, score in sorted_intents:

                    if score > 0:

                        st.write(
                            f"**{intent_name}:** {score} matches"
                        )

                st.caption(
                    "Intent categories are identified using "
                    "keyword-based classification. Match counts "
                    "are not confidence scores."
                )
