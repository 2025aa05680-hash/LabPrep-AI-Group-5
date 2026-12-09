
import uuid

import streamlit as st

from src.chat_service import ChatService

# PAGE CONFIGURATION

st.set_page_config(
    page_title="LabPrep AI",
    page_icon="🧪",
    layout="wide"
)


@st.cache_resource
def get_service(use_llm):

    return ChatService(use_llm=use_llm)

# SESSION INITIALIZATION

if "session_id" not in st.session_state:

    st.session_state.session_id = str(uuid.uuid4())

if "last_result" not in st.session_state:

    st.session_state.last_result = None

# SIDEBAR

with st.sidebar:

    st.title("🧪 LabPrep AI")

    st.caption(
        "Conversational AI | Group 5"
    )

    st.divider()

    mode = st.radio(
        "NLU execution mode",
        ["Hybrid — Gemini + fallback", "Offline"]
    )

    use_llm = mode.startswith("Hybrid")

    service = get_service(use_llm)

    if st.button(
        "New conversation",
        use_container_width=True
    ):

        st.session_state.session_id = str(uuid.uuid4())

        st.session_state.last_result = None

        st.rerun()

    st.divider()

    st.subheader("Session information")

    st.code(
        st.session_state.session_id,
        language=None
    )

    resume_id = st.text_input(
        "Resume existing session ID"
    )

    if st.button(
        "Resume conversation",
        use_container_width=True
    ):

        resume_id = resume_id.strip()

        if resume_id:

            if service.get_history(resume_id):

                st.session_state.session_id = resume_id

                st.session_state.last_result = None

                st.rerun()

            else:

                st.warning("Session not found.")

    st.divider()

    st.subheader("System architecture")

    st.markdown("""
    - TF-IDF retrieval
    - Gemini structured NLU
    - Rule-based fallback
    - Finite State Machine
    - SQLite conversation memory
    - Grounded response generation
    """)

    st.info(
        "Academic demonstration using synthetic data. "
        "Not intended for actual medical use."
    )

# MAIN INTERFACE

st.title("Laboratory Test Preparation Assistant")

st.caption(
    "Confirm your test and appointment details, "
    "and retrieve preparation instructions "
    "from a mock laboratory guide."
)

chat_column, status_column = st.columns([3, 1])

session_id = st.session_state.session_id

# CHAT HISTORY

with chat_column:

    history = service.get_history(session_id)

    if not history:

        with st.chat_message("assistant"):

            st.markdown(
                "Hello! I am your laboratory preparation "
                "assistant. Which laboratory test are "
                "you preparing for?"
            )

        st.caption(
            "Try: CBC tomorrow at 9 AM"
        )

    for item in history:

        with st.chat_message(item["role"]):

            st.markdown(item["content"])


    # PROCESS USER MESSAGE

    user_message = st.chat_input(
        "Enter your test or appointment details..."
    )

    if user_message:

        with st.chat_message("user"):

            st.markdown(user_message)

        with st.chat_message("assistant"):

            with st.spinner("Processing your request..."):

                result = service.chat(
                    session_id,
                    user_message
                )

            st.markdown(result["response"])

        st.session_state.last_result = result


# APPOINTMENT STATUS PANEL

with status_column:

    st.subheader("Appointment details")

    state = service.get_state(session_id)

    st.markdown("**Laboratory test**")

    st.write(
        state["test_name"] or "Not provided"
    )

    st.markdown("**Appointment date**")

    st.write(
        state["appointment_date"] or "Not provided"
    )

    st.markdown("**Appointment time**")

    st.write(
        state["appointment_time"] or "Not provided"
    )

    st.divider()

    if state["appointment_confirmed"]:

        st.success("Appointment confirmed")

    else:

        st.warning("Confirmation pending")

    st.caption("Dialogue state")

    st.code(
        state["state"],
        language=None
    )

    last_result = st.session_state.last_result

    if last_result:

        st.divider()

        st.subheader("Execution details")

        st.write(
            "NLU source:",
            last_result.get("nlu_source") or "N/A"
        )

        st.write(
            "Response source:",
            last_result["response_source"]
        )

        if last_result["fallback_used"]:

            st.warning("Offline fallback activated")

        latency = last_result.get("latency_ms")

        if latency is not None:

            st.metric(
                "Understanding latency",
                f"{latency:.1f} ms"
            )

        with st.expander("Structured dialogue state"):

            st.json(state)
