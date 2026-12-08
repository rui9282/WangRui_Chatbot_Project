import gradio as gr
from moodmate import MoodOracleBot

# Delay bot initialization to avoid loading heavy models at startup
bot = None

def get_bot():
    """Lazy initialization: only load the bot when first message is sent"""
    global bot
    if bot is None:
        print("🤖 Initializing MoodOracle bot (this may take a moment)...")
        bot = MoodOracleBot()
        print("✅ Bot ready!")
    return bot

def chat_fn(message, history):
    current_bot = get_bot()  # Load bot only when needed
    reply = current_bot.respond(message)
    return reply

css = """
/* Light blue background for the whole page */
body, .gradio-container {
    background: #E3F2FD !important;
}

/* White background for main chat card */
.gr-chatbot {
    background: white !important;
    border-radius: 16px !important;
    padding: 10px !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
}

/* User messages: pink background with dark text */
.gr-chat-message.user,
.user-message,
.message.user {
    background: #F8BBD0 !important;      /* Pink background */
    color: #4a4a4a !important;           /* Dark gray text */
    border-radius: 16px !important;
    padding: 10px 14px !important;
}

/* Bot messages: white background */
.gr-chat-message.bot,
.bot-message,
.message.bot {
    background: #ffffff !important;
    color: #333333 !important;
    border-radius: 16px !important;
    padding: 10px 14px !important;
}

/* Input box: rounded corners and shadow */
textarea, .gr-text-input input {
    background: #ffffff !important;
    border-radius: 999px !important;
    box-shadow: 0 4px 10px rgba(0,0,0,0.15) !important;
}

/* Buttons: pink-blue theme, rounded, smaller size */
#btn-vent, #btn-div, #btn-clear {
    border-radius: 999px !important;
    padding: 8px 18px !important;
    font-size: 0.85rem !important;
}

/* Vent button: pink */
#btn-vent {
    background: #F8BBD0 !important;
    border: 1px solid #F48FB1 !important;
    color: #4a4a4a !important;
}

/* Divination button: light blue */
#btn-div {
    background: #BBDEFB !important;
    border: 1px solid #90CAF9 !important;
    color: #1e3a8a !important;
}

/* Clear button */
#btn-clear {
    background: white !important;
    border: 1px solid #b0bec5 !important;
    color: #455A64 !important;
}
"""

with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        <div id="title"><h1>🌙 MoodOracle</h1></div>
        <div id="subtitle">An emotional companion bot that can listen to you and offer gentle divination-style guidance.</div>
        """
    )

    mood_label = gr.Markdown(
        value="",
        elem_id="moodbar"
    )

    with gr.Row():
        with gr.Column(scale=4):
            chat = gr.Chatbot(
                value=[("", "What's your name?")],
                height=360,
                avatar_images=(None, None),
                show_label=False,
                type='tuples',  # Explicitly set to suppress warning
            )

        with gr.Column(scale=1):
            gr.Markdown(
                """
                **Tips:**

                - You can start by telling me your name.  
                  I'm an emotional companion bot who can listen to your feelings and offer gentle divination-style guidance.
                - If you want to exit, you can say: `退出` / `再见` / `bye`.
                - All my divinations are symbolic and not real predictions — please rely on real-life facts. 🌙
                """,
                elem_id="tips-box"
            )

    txt = gr.Textbox(
        placeholder="You can tell me anything that's on your mind~",
        show_label=False,
    )

    with gr.Row():
        btn_vent = gr.Button("I want to confide", elem_id="btn-vent")
        btn_div = gr.Button("Help me with divination", elem_id="btn-div")
        clear_btn = gr.Button("Clear chat", elem_id="btn-clear")

    btn_vent.click(
        lambda: "I've been wanting to talk to you lately.",
        inputs=None,
        outputs=txt,
    )

    btn_div.click(
        lambda: "Help me predict my recent fortune.",
        inputs=None,
        outputs=txt,
    )

    def respond(message, chat_history):
        bot_reply = chat_fn(message, chat_history)
        chat_history.append((message, bot_reply))

        current_bot = get_bot()
        mood = getattr(current_bot, "last_mood", None)
        emoji_map = {
            "positive": "😊",
            "neutral": "😐",
            "negative": "😔",
        }
        emoji = emoji_map.get(mood, "🤍")
        if mood is None:
            mood_text = ""
        else:
            mood_text = f"Current mood I sense: **{mood}** {emoji}"

        return "", chat_history, mood_text


    def clear_chat():
        if bot is not None:  # Only reset if bot was already initialized
            bot.reset_conversation()
        initial = [("", "What's your name?")]
        mood_text = ""
        return initial, mood_text


    txt.submit(respond, [txt, chat], [txt, chat, mood_label])
    clear_btn.click(clear_chat, None, [chat, mood_label], queue=False)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
