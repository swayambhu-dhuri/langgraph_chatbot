import streamlit as st
from langchain_core.messages import HumanMessage

from backend import chatbot

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'THREAD_ID' not in st.session_state:
    st.session_state['thread_id'] = 'thread_1'

thread_id = st.session_state['thread_id']

CONFIG = {
    "configurable": {
        "thread_id": thread_id
    }
}

message_history = st.session_state['message_history']
#loading the conversation
for message in message_history:
    with st.chat_message(message['role']):
        st.text(message['content'])


user_input = st.chat_input('Type here')

if user_input:

    message_history.append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    # for message_chunk in chatbot.stream(
    #     {'messages': [HumanMessage(content=user_input)]},
    #     config=CONFIG,
    #     stream_mode='messages'
    #
    # ):
    #     if message_chunk.content:
            # ai_message = message_chunk.content
            #
            # message_history.append({'role': 'assistant', 'content': ai_message})
    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages'
            )
        )

    message_history.append({'role': 'assistant', 'content': ai_message})

# with st.chat_message('user'):
#     st.text('Hi')
#
# with st.chat_message('assistant'):
#     st.text('How can I help you?')
#
#
# with st.chat_message('user'):
#     st.text('My name is Swayambhu')
#
# user_input = st.chat_input('Type here')
#
# if user_input:
#     with st.chat_message('user'):
#         st.text(user_input)