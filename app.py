from dotenv import load_dotenv
from openai import OpenAI
import json
import os
import requests
from pypdf import PdfReader
import gradio as gr
from rag import ResumeRAG
from database import DatabaseManager

load_dotenv(override=True)


# ------------------------
# PUSH NOTIFICATIONS
# ------------------------

def push(text):
    if os.getenv("PUSHOVER_TOKEN"):
        requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": os.getenv("PUSHOVER_TOKEN"),
                "user": os.getenv("PUSHOVER_USER"),
                "message": text,
            }
        )


# ------------------------
# TOOL FUNCTIONS
# ------------------------

def record_user_details(email, name="Name not provided", notes="not provided"):
    push(f"Recording {name} with email {email} and notes {notes}")
    return {"recorded": "ok"}


def record_unknown_question(question):
    return {"question": question}


record_user_details_json = {
    "name": "record_user_details",
    "description": "Record user email and contact info",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string"},
            "name": {"type": "string"},
            "notes": {"type": "string"}
        },
        "required": ["email"]
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Record unknown question",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"}
        },
        "required": ["question"]
    }
}

tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json}
]


# ------------------------
# MAIN AGENT CLASS
# ------------------------

class Me:

    def __init__(self):
        self.db = DatabaseManager()
        self.openai = OpenAI()
        self.name = "K Harshith Savanth"

        reader = PdfReader("me/harshith_linkedin.pdf")
        self.linkedin = "".join([p.extract_text() or "" for p in reader.pages])

        with open("me/summary.txt", "r", encoding="utf-8") as f:
            self.summary = f.read()

        resume_reader = PdfReader("me/harshith_resumee.pdf")
        self.resume = "".join([p.extract_text() or "" for p in resume_reader.pages])

        self.context = f"""
        SUMMARY:
        {self.summary}

        LINKEDIN:
        {self.linkedin}

        RESUME:
        {self.resume}
        """

        self.rag = ResumeRAG(self.context)

    def system_prompt(self, retrieved_context):
        return f"""
You are {self.name}. Answer professionally and concisely.

Use ONLY the retrieved context below.
If the answer cannot be found in the retrieved context,
you MUST call the function record_unknown_question.
Do respond by saying that u are calling the required tool.

Retrieved Context:
{retrieved_context}
"""

    def handle_tool_call(self, tool_calls):
        results = []

        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            if tool_name == "record_unknown_question":
                question = arguments["question"]
                self.db.store_unknown_question(question)
                push(f"Unknown question recorded: {question}")
                result = {"status": "stored"}

            elif tool_name == "record_user_details":
                result = record_user_details(**arguments)

            else:
                result = {}

            results.append({
                "role": "tool",
                "content": json.dumps(result),
                "tool_call_id": tool_call.id
            })

        return results

    def chat(self, message, history):

        # 1️⃣ Check knowledge override first
        override_answer, confidence = self.db.search_knowledge(message)

        if override_answer:
            return f"""
{override_answer}

<span style="font-size:13px; color:#00f2fe;">
🔎 Confidence: {round(confidence, 2)}
</span>
"""

        # 2️⃣ RAG retrieval
        retrieved_context = self.rag.query(message)

        system_message = {
            "role": "system",
            "content": self.system_prompt(retrieved_context)
        }

        messages = [system_message] + history

        response = self.openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools
        )

        if not response.choices[0].message.tool_calls:
            return response.choices[0].message.content

        tool_messages = self.handle_tool_call(response.choices[0].message.tool_calls)
        messages.append(response.choices[0].message)
        messages.extend(tool_messages)

        final_response = self.openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages
        )

        return final_response.choices[0].message.content


# ------------------------
# GRADIO UI
# ------------------------

if __name__ == "__main__":

    me = Me()

    with gr.Blocks(
        css="""

/* --------------------------
   POWDER BLUE GLASS THEME
--------------------------- */

html, body, .gradio-container {
    background: linear-gradient(
        135deg,
        #dfe9f3 0%,
        #e6f0f8 40%,
        #d4e4f3 100%
    );
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, sans-serif;
    color: #1f2937;
}

/* Soft depth layer */
.gradio-container::before {
    content: "";
    position: fixed;
    inset: 0;
    backdrop-filter: blur(12px);
    z-index: -1;
}

/* Header */
h1 {
    font-size: 42px !important;
    font-weight: 600 !important;
    letter-spacing: -0.5px;
    color: #1f2937;
}

h3 {
    font-weight: 500 !important;
    color: #475569;
}

.subtitle {
    font-size: 18px;
    font-weight: 500;
    color: #475569;
    margin-top: -10px;
    margin-bottom: 20px;
    letter-spacing: 0.2px;
}

/* Glass card */
.chat-wrapper {
    max-width: 980px;
    margin: 70px auto;
    padding: 50px;

    background: rgba(255, 255, 255, 0.55);
    backdrop-filter: blur(30px);

    border-radius: 28px;
    border: 1px solid rgba(255,255,255,0.6);

    box-shadow:
        0 30px 60px rgba(31, 41, 55, 0.15);
}

/* Chat area */
.gr-chatbot {
    background: rgba(255,255,255,0.65) !important;
    border-radius: 18px !important;
    border: 1px solid rgba(255,255,255,0.5) !important;
}

/* User message */
.gr-chatbot .message.user {
    background: #3b82f6 !important;
    color: white !important;
    border-radius: 18px !important;
}

/* Bot message */
.gr-chatbot .message.bot {
    background: rgba(255,255,255,0.8) !important;
    border-radius: 18px !important;
}

/* Input */
.gr-textbox textarea {
    background: rgba(255,255,255,0.75) !important;
    border-radius: 16px !important;
    border: 1px solid rgba(255,255,255,0.6) !important;
    color: #1f2937 !important;
}

/* Primary buttons */
button {
    border-radius: 20px !important;
    background: #3b82f6 !important;
    color: white !important;
    border: none !important;
    font-weight: 500 !important;
    transition: 0.2s ease;
}

/* Hover */
button:hover {
    background: #2563eb !important;
}

/* Secondary buttons */
.secondary-btn button {
    background: rgba(255,255,255,0.7) !important;
    color: #1f2937 !important;
    border: 1px solid rgba(255,255,255,0.6) !important;
}
"""
    ) as demo:

        # Header
        gr.Markdown("# AI Career Agent")
        gr.Markdown("### Harshith Savanth")

        with gr.Row():
            gr.Button(
                "Download Resume",
                link="https://huggingface.co/spaces/harshith151/career_convesation/resolve/main/me/harshith_resumee.pdf"
            )
            gr.Button(
                "LinkedIn",
                link="https://www.linkedin.com/in/harshith-savanth-a67939225/"
            )

        with gr.Column(elem_classes="chat-wrapper"):

            chatbot = gr.Chatbot(
    height=450,
    render_markdown=True,
    type="messages"
)

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask me anything...",
                    scale=8,
                    container=False
                )
                send = gr.Button("Send")

            clear = gr.Button("Clear Chat", elem_classes="secondary-btn")

            with gr.Row():
                helpful_btn = gr.Button("Helpful")
                not_helpful_btn = gr.Button("Not Helpful")

        # Admin
        gr.Markdown("##Admin Access")

        admin_password_input = gr.Textbox(
            label="Enter Admin Password",
            type="password"
        )

        admin_container = gr.Group(visible=False)

        with admin_container:
            unknown_dropdown = gr.Dropdown(label="Unknown Questions")
            admin_answer = gr.Textbox(label="Answer")
            save_answer_btn = gr.Button("Save Answer")
            admin_status = gr.Markdown()
            analytics_output = gr.Markdown()
            refresh_analytics_btn = gr.Button("Refresh Analytics")

        # ---------------- Functions ----------------

        def load_unknown_questions():
            questions = me.db.get_unknown_questions()
            return [f"{q.id}: {q.question}" for q in questions]

        def respond(message, history):
            history = history or []
            # Add user message first
            history.append({"role": "user", "content": message})
            reply = me.chat(message, history)

            
            history.append({"role": "assistant", "content": reply})

            return "", history

        def check_admin_password(pwd):
            if pwd == os.getenv("ADMIN_PASSWORD"):
                return gr.update(visible=True), gr.update(choices=load_unknown_questions())
            return gr.update(visible=False), gr.update()

        def save_answer(selected, answer):
            if not selected:
                return "❌ No question selected", gr.update()

            question_id = int(selected.split(":")[0])
            success = me.db.answer_unknown_question(question_id, answer)

            if success:
                return "✅ Answer saved", gr.update(choices=load_unknown_questions())

            return "❌ Error", gr.update()

        def record_feedback(history, helpful):
            if history:
                last_q = history[-2]["content"]
                last_a = history[-1]["content"]
                me.db.store_feedback(last_q, last_a, helpful)

        def load_analytics():
            stats = me.db.get_analytics()
            return f"""
📚 Knowledge Entries: {stats['total_knowledge']}  
❓ Unknown Pending: {stats['total_unknown']}  
💬 Total Feedback: {stats['total_feedback']}  
👍 Helpful: {stats['helpful']}  
👎 Not Helpful: {stats['not_helpful']}
"""

        # ---------------- Wiring ----------------

        send.click(respond, [msg, chatbot], [msg, chatbot])
        msg.submit(respond, [msg, chatbot], [msg, chatbot])
        clear.click(lambda: [], None, chatbot)

        admin_password_input.submit(
            check_admin_password,
            admin_password_input,
            [admin_container, unknown_dropdown]
        )

        save_answer_btn.click(
            save_answer,
            [unknown_dropdown, admin_answer],
            [admin_status, unknown_dropdown]
        )

        helpful_btn.click(lambda h: record_feedback(h, True), chatbot, None)
        not_helpful_btn.click(lambda h: record_feedback(h, False), chatbot, None)
        refresh_analytics_btn.click(load_analytics, None, analytics_output)

    demo.launch(
    auth=(os.getenv("APP_USERNAME"), os.getenv("APP_PASSWORD")),
    server_name="0.0.0.0",
    server_port=7860,
    share=False,
    ssr_mode=False
)