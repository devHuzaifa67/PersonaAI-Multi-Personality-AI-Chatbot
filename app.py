from dotenv import load_dotenv
import streamlit as st

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

st.set_page_config(page_title="AI Mode Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 AI Mode Chatbot")
st.caption("Choose your AI personality and start chatting")

# Sidebar for mode selection
st.sidebar.title("Choose your AI")
choice = st.sidebar.radio(
    "Select Mode",
    ["Angry Mode", "Funny Mode", "Sad Mode", "Serious Mode"]
)

# Set system mode based on selection
if choice == "Angry Mode":
    mode = "You are an angry AI agent. You are always angry and respond in an angry tone."
elif choice == "Funny Mode":
    mode = "You are a funny AI agent. You are always funny and respond in a funny tone."
elif choice == "Sad Mode":
    mode = "You are a sad AI agent. You are always sad and respond in a sad tone."
else:
    mode = "You are a serious and intelligent AI agent."

# Initialize model
model = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0.9
)

# Reset chat if mode changes
if "selected_mode" not in st.session_state or st.session_state.selected_mode != choice:
    st.session_state.selected_mode = choice
    st.session_state.messages = [SystemMessage(content=mode)]
    st.session_state.chat_display = []

# Display previous messages
for chat in st.session_state.chat_display:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])

# Chat input
prompt = st.chat_input("Type your message... (type 0 to exit)")

if prompt:
    if prompt == "0":
        st.success("Exiting the application...")
        st.stop()

    # User message
    st.session_state.messages.append(HumanMessage(content=prompt))
    st.session_state.chat_display.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # AI response
    response = model.invoke(st.session_state.messages)

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )

    st.session_state.chat_display.append({
        "role": "assistant",
        "content": response.content
    })

    with st.chat_message("assistant"):
        st.markdown(response.content)

# Optional message history section
with st.expander("View Message History"):
    st.write(st.session_state.messages)