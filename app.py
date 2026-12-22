
import streamlit as st
import sys
from pathlib import Path

# Import project modules
sys.path.insert(0, str(Path(__file__).parent / "src"))

import scenario_manager as sm
import uploaded_document_qa as qa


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

        # Extract PDF text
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

        # Display extracted pages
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

        st.subheader(
            "Ask Questions About Your Uploaded PDF"
        )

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

            st.caption(
                "Document loaded from this client's cache."
            )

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

        st.info(
            "No private meeting records for this client."
        )

except Exception as e:

    st.error(f"Meeting records loading error: {e}")
