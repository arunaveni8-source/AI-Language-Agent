
import streamlit as st
from langchain_ollama import ChatOllama

# --------------------------------
# Page Configuration
# --------------------------------
st.set_page_config(
    page_title="AI Language Agent",
    page_icon="🤖",
    layout="centered"
)

# --------------------------------
# Session State
# --------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "latest_response" not in st.session_state:
    st.session_state.latest_response = ""

# --------------------------------
# Sidebar Settings
# --------------------------------
st.sidebar.title("⚙️ Settings")

model_name = st.sidebar.selectbox(
    "🤖 AI Model",
    ["gemma3:1b"]
)

temperature = st.sidebar.slider(
    "🌡️ Creativity",
    min_value=0.0,
    max_value=1.0,
    value=0.3,
    step=0.1
)

st.sidebar.info(
    "Gemma 3:1B is running locally through Ollama."
)

st.sidebar.markdown("---")

st.sidebar.write(
    "📏 Maximum input length: 5000 characters"
)

if st.sidebar.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.session_state.latest_response = ""
    st.rerun()

# --------------------------------
# Ollama LLM
# --------------------------------
llm = ChatOllama(
    model=model_name,
    temperature=temperature,
    client_kwargs={"timeout": 120}
)

# --------------------------------
# Title
# --------------------------------
st.markdown(
    "<h1 style='text-align:center;'>🤖 AI Language Agent</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>"
    "Translation • Sentence Completion • English Explanation"
    "</p>",
    unsafe_allow_html=True
)

# --------------------------------
# Task Selection
# --------------------------------
task = st.selectbox(
    "🎯 Choose a task",
    [
        "General Chat",
        "Translation",
        "Sentence Completion",
        "English Explanation"
    ]
)

# --------------------------------
# Target Language
# --------------------------------
target_language = ""

if task == "Translation":

    target_language = st.text_input(
        "🌐 Target Language",
        placeholder="Example: Tamil, Hindi, French..."
    )

# --------------------------------
# Display Chat History
# --------------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

# --------------------------------
# Chat Input
# --------------------------------
user_input = st.chat_input(
    "💬 Type your message..."
)

# --------------------------------
# Process User Message
# --------------------------------
if user_input:

    user_input = user_input.strip()

    # --------------------------------
    # Validation
    # --------------------------------
    if not user_input:

        st.warning("⚠️ Please enter some text.")

    elif len(user_input) > 5000:

        st.warning(
            "⚠️ Your input is too long. "
            "Please keep it below 5000 characters."
        )

    elif task == "Translation" and not target_language.strip():

        st.warning(
            "⚠️ Please enter the target language."
        )

    else:

        # --------------------------------
        # Display User Message
        # --------------------------------
        with st.chat_message("user"):
            st.write(user_input)

        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        # --------------------------------
        # Task Prompt
        # --------------------------------
        if task == "Translation":

            prompt = f"""
You are a professional multilingual translator.

Translate the following text into {target_language}.

Rules:
- Preserve the original meaning.
- Use natural grammar.
- Do not add unnecessary information.
- Return only the translation.

Text:
{user_input}
"""

        elif task == "Sentence Completion":

            prompt = f"""
You are an English writing assistant.

Complete the following sentence naturally.

Rules:
- Keep the original meaning.
- Use correct grammar.
- Make it sound natural.
- Give one clear completion.

Sentence:
{user_input}
"""

        elif task == "English Explanation":

            prompt = f"""
You are a friendly English teacher.

Explain the following in simple English.

Rules:
- Use easy words.
- Explain the main idea clearly.
- Give an example if useful.
- Keep the explanation concise.

Text:
{user_input}
"""

        else:

            prompt = f"""
You are a helpful AI assistant.

Answer the following question clearly.

Rules:
- Understand the user's intent.
- Give a direct answer.
- Use simple language.
- Give an example if useful.
- Do not invent facts.

Question:
{user_input}
"""

        # --------------------------------
        # Conversation Context
        # --------------------------------
        conversation = ""

        for message in st.session_state.messages[-10:-1]:

            role = message["role"]
            content = message["content"]

            conversation += f"{role}: {content}\n"

        final_prompt = f"""
You are an AI Language Agent.

Previous conversation:
{conversation}

Current task:
{prompt}

Give the best possible response.
"""

        # --------------------------------
        # Generate Response
        # --------------------------------
        with st.chat_message("assistant"):

            with st.spinner("🤖 Gemma is thinking..."):

                try:

                    response = llm.invoke(final_prompt)

                    answer = response.content.strip()

                    if not answer:

                        st.warning(
                            "⚠️ The AI returned an empty response."
                        )

                    else:

                        st.write(answer)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                        st.session_state.latest_response = answer

                except Exception:

                    st.error(
                        "❌ Unable to generate a response."
                    )

                    st.info(
                        "Please make sure Ollama is running "
                        "and Gemma 3:1B is installed."
                    )

                    if st.session_state.messages:
                        st.session_state.messages.pop()

# --------------------------------
# Download Response
# --------------------------------
if st.session_state.latest_response:

    st.subheader("📌 Response Actions")

    st.download_button(
        label="📥 Download Latest Response",
        data=st.session_state.latest_response,
        file_name="ai_response.txt",
        mime="text/plain",
        use_container_width=True
    )
