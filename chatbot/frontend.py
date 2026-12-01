import uuid

import streamlit as st

from backend import build_graph, load_history, retrieve_all_threads, stream_reply


# **************************************** utility functions *************************

@st.cache_resource
def get_graph():
    # Cached so the in-memory checkpointer survives Streamlit reruns.
    return build_graph()


chatbot = get_graph()


def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []


# **************************************** Session Setup ******************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

add_thread(st.session_state['thread_id'])


# **************************************** Sidebar UI *********************************

st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(thread_id, key=f'thread_{thread_id}'):
        st.session_state['thread_id'] = thread_id
        st.session_state['message_history'] = load_history(chatbot, thread_id)


# **************************************** Main UI ************************************

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            stream_reply(chatbot, st.session_state['thread_id'], user_input)
        )

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
