import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import scenario_manager as sm

st.set_page_config(
    page_title="Vaidh - Legal AI Assistant",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Vaidh - Legal AI Assistant")
st.caption("Applied AI Legal Document Assistant")

# Select client
matter_id = st.selectbox(
    "Select Client",
    options=["matter-a", "matter-b"],
    format_func=lambda x: "Client A" if x == "matter-a" else "Client B",
    key="selected_matter"
)

st.divider()

# Clear selected client's cache
if st.button("Clear cache for selected client"):
    sm.clear_matter_cache(matter_id)
    st.success("Selected client's cache cleared.")

# Client documents
st.subheader("Client Documents")

try:
    documents = sm.get_client_documents(matter_id)

    document_options = {
        f'{doc["document_id"]} - Version {doc["version_id"]}': doc
        for doc in documents
    }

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

    result = sm.get_cached_result(matter_id, cache_key)

    if result is None:
        result = sm.read_document(
            matter_id,
            selected_doc["document_id"],
            selected_doc["version_id"]
        )
        sm.cache_result(matter_id, cache_key, result)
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

except Exception as e:
    st.error(f"Document loading error: {e}")

st.divider()

# Meeting records
st.subheader("Meeting Records")

try:
    meetings = sm.get_meeting_documents(matter_id)

    if meetings:
        for meeting in meetings:
            meeting_cache_key = f'meeting:{meeting["document_id"]}'
            meeting_text = sm.get_cached_result(
                matter_id,
                meeting_cache_key
            )

            if meeting_text is None:
                meeting_path = sm.DATASET_DIR / meeting["path"]
                meeting_text = meeting_path.read_text(encoding="utf-8")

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
    st.error(f"Meeting loading error: {e}")

st.divider()

# Generated meeting minutes
st.subheader("Generated Meeting Minutes")

try:
    meetings = sm.get_meeting_documents(matter_id)

    if meetings:
        meeting_names = {
            meeting["document_id"]: meeting
            for meeting in meetings
        }

        selected_meeting = st.selectbox(
            "Select meeting for minutes",
            options=list(meeting_names.keys()),
            key=f"minutes_meeting_{matter_id}"
        )

        if st.button(
            "Generate Meeting Minutes",
            key=f"generate_minutes_{matter_id}"
        ):
            minutes = sm.generate_meeting_minutes(
                matter_id,
                selected_meeting
            )
            st.session_state[
                f"minutes_display_{matter_id}_{selected_meeting}"
            ] = minutes

        minutes_key = (
            f"minutes_display_{matter_id}_{selected_meeting}"
        )

        if minutes_key in st.session_state:
            minutes = st.session_state[minutes_key]

            st.caption(minutes["notice"])
            st.write("**Meeting date:**", minutes["meeting_date"])

            for section, heading in [
                ("decisions", "Decisions"),
                ("actions", "Action-related statements"),
                ("open_questions", "Open questions and uncertainties"),
                ("risks_and_caveats", "Risks and caveats")
            ]:
                st.markdown(f"#### {heading}")

                if minutes[section]:
                    for item in minutes[section]:
                        st.write("- " + item)
                else:
                    st.info("No statements extracted for this section.")

    else:
        st.info(
            "No private meeting transcripts are assigned to this client."
        )

except Exception as e:
    st.error(f"Meeting minutes error: {e}")

st.divider()

st.caption(
    "Vaidh | Matter-specific documents, meetings, minutes and caching"
)
