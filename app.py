import streamlit as st
import sys
from pathlib import Path

# --------------------------------------------------
# PROJECT MODULES
# --------------------------------------------------

sys.path.insert(0, str(Path(__file__).parent / "src"))

import scenario_manager as sm
import uploaded_document_qa as qa
import legal_research as lr


# --------------------------------------------------
# LEGAL RESEARCH ENGINE
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading legal research corpus and search models...")
def get_legal_research_engine():
    return lr.LegalResearchEngine()


def get_pdf_url(document):
    """
    Return the original PDF URL when the corpus contains one.
    Does not use a judgment webpage URL as a PDF link.
    """
    provenance = document.get("provenance", {})

    if isinstance(provenance, dict):
        for key in ("pdf_url", "source_pdf_url"):
            value = provenance.get(key)
            if isinstance(value, str) and value.startswith(("http://", "https://")):
                return value

    if isinstance(provenance, list):
        for item in provenance:
            if isinstance(item, dict):
                for key in ("pdf_url", "source_pdf_url"):
                    value = item.get(key)
                    if isinstance(value, str) and value.startswith(("http://", "https://")):
                        return value

    for key in ("pdf_url", "source_pdf_url"):
        value = document.get(key)
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value

    return None


def show_research_results(engine, results, key_prefix):
    """Display retrieved documents and allow exact passage inspection."""

    if not results:
        st.info("No matching results were found.")
        return

    options = {}

    for index, item in enumerate(results):
        label = (
            f"{index + 1}. {item['title']} "
            f"({item['document_id']})"
        )
        options[label] = item

    selected_label = st.selectbox(
        "Select a result to inspect its evidence",
        options=list(options.keys()),
        key=f"{key_prefix}_selection"
    )

    selected = options[selected_label]

    st.markdown(f"**{selected['title']}**")
    st.write("Document ID:", selected["document_id"])
    st.write("Court:", selected["court"])
    st.write("Decision date:", selected["decision_date"])
    st.write("Retrieval source:", selected["retrieval_source"])
    st.write("Retrieval score:", round(selected["score"], 5))

    passage = selected.get("passage")

    if not passage:
        st.warning("No passage could be extracted for this result.")
        return

    st.markdown("#### Retrieved passage")

    st.text_area(
        "Exact text from the public corpus",
        value=passage["text"],
        height=250,
        key=f"{key_prefix}_passage"
    )

    st.caption(
        f"Corpus character offsets: "
        f"{passage['offset_start']}–{passage['offset_end']}"
    )

    pages = passage.get("pages", [])

    if pages:
        document = engine.document_map.get(
            selected["document_id"], {}
        )

        pdf_url = get_pdf_url(document)

        st.markdown("**Original PDF page mapping**")

        for page in pages:
            st.write(f"Original PDF page: {page}")

            if pdf_url:
                st.markdown(
                    f"[Open original PDF at page {page}]"
                    f"({pdf_url}#page={page})"
                )
            else:
                st.caption(
                    "Page mapping is available, but an original PDF URL "
                    "is not available in the corpus."
                )
    else:
        st.caption(
            "Original PDF page mapping is unavailable for this document. "
            "The passage above is from the public text corpus."
        )


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Vaidh - Legal AI Assistant",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Vaidh - Legal AI Assistant")
st.caption("Applied AI Legal Document Assistant")


# --------------------------------------------------
# CLIENT SELECTION
# --------------------------------------------------

matter_id = st.selectbox(
    "Select Client",
    options=["matter-a", "matter-b"],
    format_func=lambda x: "Client A" if x == "matter-a" else "Client B",
    key="selected_matter"
)

st.divider()


# --------------------------------------------------
# CLEAR CLIENT CACHE
# --------------------------------------------------

if st.button("Clear cache for selected client"):
    sm.clear_matter_cache(matter_id)
    st.success("Selected client's cache cleared.")


# --------------------------------------------------
# UPLOAD NEW LEGAL DOCUMENTS
# --------------------------------------------------

st.subheader("Upload New Legal Document")

uploaded_file = st.file_uploader(
    "Choose a legal PDF",
    type=["pdf"],
    key=f"upload_{matter_id}"
)

if uploaded_file is not None:

    upload_dir = Path("uploads") / matter_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = Path(uploaded_file.name).name
    save_path = upload_dir / safe_filename
    file_bytes = uploaded_file.getvalue()

    if save_path.exists():

        if save_path.read_bytes() != file_bytes:
            st.error(
                "A different file with this name already exists. "
                "Rename your PDF and upload again."
            )

    else:
        save_path.write_bytes(file_bytes)

    if save_path.is_file() and save_path.read_bytes() == file_bytes:

        st.success(f"Ready to process: {safe_filename}")

        pages_key = f"uploaded_pages_{matter_id}_{safe_filename}"

        if st.button(
            "Extract text from uploaded PDF",
            key=f"extract_{matter_id}_{safe_filename}"
        ):

            try:
                pages = sm.process_uploaded_pdf(
                    matter_id,
                    save_path
                )

                st.session_state[pages_key] = pages

                st.success(
                    "PDF text extracted and saved successfully!"
                )

            except Exception as e:
                st.error(f"PDF processing failed: {e}")

        if pages_key in st.session_state:

            for page in st.session_state[pages_key]:

                st.markdown(
                    f"**Page {page['page_number']} "
                    f"({page['extraction_method']})**"
                )

                st.text_area(
                    f"Extracted text - Page {page['page_number']}",
                    value=page["text"],
                    height=200,
                    key=(
                        f"uploaded_{matter_id}_"
                        f"{safe_filename}_{page['page_number']}"
                    )
                )


# --------------------------------------------------
# SEARCH UPLOADED DOCUMENT
# --------------------------------------------------

if uploaded_file is not None:

    pages_key = f"uploaded_pages_{matter_id}_{safe_filename}"

    if pages_key in st.session_state:

        st.divider()

        st.subheader("Ask Questions About Your Uploaded PDF")

        question = st.text_input(
            "Enter your question",
            key=f"upload_question_{matter_id}_{safe_filename}"
        )

        if st.button(
            "Search Uploaded Document",
            key=f"search_upload_{matter_id}_{safe_filename}"
        ):

            if question.strip():

                results = qa.search_uploaded_document(
                    st.session_state[pages_key],
                    question
                )

                if results:

                    st.markdown("### Matching Evidence")

                    for item in results:

                        st.markdown(
                            f"**Page {item['page_number']}** "
                            f"— Score: {item['score']}"
                        )

                        st.write(item["evidence"])

                else:

                    st.warning(
                        "No matching evidence found in this document."
                    )

            else:

                st.warning("Please enter a question.")


st.divider()


# --------------------------------------------------
# CLIENT DOCUMENTS
# --------------------------------------------------

st.subheader("Client Documents")

try:

    documents = sm.get_client_documents(matter_id)

    document_options = {
        f'{doc["document_id"]} - Version {doc["version_id"]}': doc
        for doc in documents
    }

    if document_options:

        selected_label = st.selectbox(
            "Select Document",
            options=list(document_options.keys()),
            key=f"document_selection_{matter_id}"
        )

        selected_doc = document_options[selected_label]

        cache_key = (
            f'document:{selected_doc["document_id"]}:'
            f'{selected_doc["version_id"]}'
        )

        result = sm.get_cached_result(
            matter_id,
            cache_key
        )

        if result is None:

            result = sm.read_document(
                matter_id,
                selected_doc["document_id"],
                selected_doc["version_id"]
            )

            sm.cache_result(
                matter_id,
                cache_key,
                result
            )

            st.caption("Document loaded and cached.")

        else:

            st.caption("Document loaded from this client's cache.")

        st.write("**Selected client:**", matter_id)
        st.write("**Document:**", result["document_id"])
        st.write("**Version:**", result["version_id"])

        if result["newer_versions"]:

            st.warning(
                "A newer version exists: "
                + ", ".join(result["newer_versions"])
            )

        st.text_area(
            "Document Contents",
            value=result["text"],
            height=350,
            key=(
                f'document_text_{matter_id}_'
                f'{result["document_id"]}_{result["version_id"]}'
            )
        )

    else:

        st.info("No client documents available.")

except Exception as e:

    st.error(f"Document loading error: {e}")


st.divider()


# --------------------------------------------------
# MEETING RECORDS
# --------------------------------------------------

st.subheader("Meeting Records")

try:

    meetings = sm.get_meeting_documents(matter_id)

    if meetings:

        for meeting in meetings:

            meeting_cache_key = (
                f'meeting:{meeting["document_id"]}'
            )

            meeting_text = sm.get_cached_result(
                matter_id,
                meeting_cache_key
            )

            if meeting_text is None:

                meeting_path = (
                    sm.DATASET_DIR / meeting["path"]
                )

                meeting_text = meeting_path.read_text(
                    encoding="utf-8"
                )

                sm.cache_result(
                    matter_id,
                    meeting_cache_key,
                    meeting_text
                )

            with st.expander(meeting["document_id"]):
                st.text(meeting_text)

    else:

        st.info("No private meeting records for this client.")

except Exception as e:

    st.error(f"Meeting records loading error: {e}")


st.divider()


# --------------------------------------------------
# LEGAL RESEARCH
# --------------------------------------------------

st.title("⚖️ Legal Research")
st.write(
    "Search the public legal corpus, compare Hybrid retrieval with "
    "case-family graph expansion, and inspect the source passages."
)

st.info(
    "Legal Research searches the public corpus. Client documents are not "
    "added to the public corpus or shared between clients."
)

try:

    engine = get_legal_research_engine()

    st.caption(
        f"Public corpus loaded: {len(engine.documents)} documents"
    )

    research_mode = st.radio(
        "Choose your question source",
        [
            "Enter my own question",
            "Use an evaluation question",
            "Suggest a question from Client A petition"
        ],
        key="legal_research_mode"
    )

    question = ""

    if research_mode == "Enter my own question":

        question = st.text_area(
            "Enter your legal research question",
            key="legal_question"
        )

    elif research_mode == "Use an evaluation question":

        evaluation_questions = engine.load_evaluation_questions()

        question_options = {
            (
                f"{item['query_id']} - "
                f"{item['question']}"
            ): item["question"]
            for item in evaluation_questions
        }

        selected_question = st.selectbox(
            "Select an evaluation question",
            options=list(question_options.keys()),
            key="selected_evaluation_question"
        )

        question = question_options[selected_question]

        st.text_area(
            "Selected research question",
            value=question,
            height=100,
            disabled=True,
            key="evaluation_question_display"
        )

    else:

        if matter_id != "matter-a":

            st.warning(
                "This question-suggestion feature is available only "
                "when Client A is selected."
            )

        else:

            if st.button(
                "Suggest question from Client A petition",
                key="suggest_petition_question"
            ):

                try:
                    suggestion = engine.suggest_question_from_petition()
                    st.session_state["legal_question"] = suggestion
                    st.success(
                        "A question suggestion was created. "
                        "You can edit it before searching."
                    )

                except Exception as e:
                    st.error(f"Could not read Client A petition: {e}")

            question = st.text_area(
                "Edit the suggested research question",
                key="legal_question"
            )

            st.caption(
                "The suggestion uses keyword extraction from the petition. "
                "It is not an AI-generated legal interpretation."
            )

    if st.button(
        "Search Public Legal Corpus",
        type="primary",
        key="run_legal_research"
    ):

        if not question.strip():

            st.warning("Please enter or select a research question.")

        else:

            with st.spinner("Searching the public legal corpus..."):

                hybrid_results = engine.search(
                    question.strip(),
                    graph_enabled=False
                )

                graph_results = engine.search(
                    question.strip(),
                    graph_enabled=True
                )

                st.session_state["legal_research_question"] = question.strip()
                st.session_state["legal_hybrid_results"] = hybrid_results
                st.session_state["legal_graph_results"] = graph_results

    # Display the most recently submitted search
    if (
        "legal_research_question" in st.session_state
        and "legal_hybrid_results" in st.session_state
    ):

        st.markdown("### Search question")
        st.write(st.session_state["legal_research_question"])

        st.markdown("### Compare retrieval methods")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Hybrid retrieval")
            st.caption(
                "Combines sparse BM25 and dense LSA rankings "
                "using Reciprocal Rank Fusion."
            )

            show_research_results(
                engine,
                st.session_state["legal_hybrid_results"],
                "hybrid_results"
            )

        with col2:

            st.subheader("Hybrid + Case-family graph")
            st.caption(
                "Starts with Hybrid results and expands using shared "
                "case-family identifiers."
            )

            show_research_results(
                engine,
                st.session_state["legal_graph_results"],
                "graph_results"
            )

        st.caption(
            "Graph expansion uses shared case-family identifiers. "
            "It does not establish that one judgment directly cites another."
        )

        st.warning(
            "These are retrieved legal passages for research assistance, "
            "not verified legal advice or a determination of current law. "
            "Check the original source before relying on a passage."
        )

except Exception as e:

    st.error(f"Legal Research could not be loaded: {e}")
    st.info(
        "Check that the public corpus exists and that "
        "src/legal_research.py is available."
    )

