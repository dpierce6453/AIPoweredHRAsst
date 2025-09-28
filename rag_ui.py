# rag_ui.py
import gradio as gr
from rag_hr_chatbot import ask_question  # import your function

# We’ll keep session ID static here; for multiple users you can generate one per client
SESSION_ID = "gradio-session-1"

def chat_fn(user_input, history):
    """
    user_input: the latest question from the user.
    history: list of [user, assistant] pairs maintained by gr.ChatInterface.
    We call our RAG pipeline with the new question and return updated history.
    """
    answer = ask_question(user_input, session_id=SESSION_ID)
    history.append((user_input, answer))
    return history, ""  # return updated history and clear input box

with gr.Blocks() as demo:
    gr.Markdown("# HR Policy Chatbot (RAG)")
    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(label="Ask about HR policies:")
    clear = gr.Button("Clear chat")

    state = gr.State([])  # to hold history

    def submit_message(user_message, history):
        answer = ask_question(user_message, session_id=SESSION_ID)
        history.append((user_message, answer))
        return history, ""  # update chatbot and clear textbox

    msg.submit(submit_message, [msg, state], [chatbot, msg])
    clear.click(lambda: ([], ""), None, [chatbot, msg], queue=False)

demo.launch()
