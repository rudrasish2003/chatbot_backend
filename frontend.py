import streamlit as st
import requests
import tempfile
import time

API_URL = "http://127.0.0.1:8000"  # FastAPI backend

st.set_page_config(page_title="Gemini Chat", page_icon="🤖", layout="centered")
st.title("🤖 Gemini Chat (FastAPI Connected)")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "just_responded" not in st.session_state:
    st.session_state.just_responded = False


# Avatar overlay HTML
def avatar_overlay_html(text, key, auto_play=False):
    clean_text = text.replace('"', '\\"').replace("'", "\\'").replace("\n", " ")
    auto_play_script = f"openOverlay_{key}();" if auto_play else ""

    return f"""
    <style>
    #overlay_{key} {{
        position: fixed;
        top: 0; left: 0;
        width: 100%; height: 100%;
        background: rgba(0,0,0,0.7);
        display: none;
        justify-content: center;
        align-items: center;
        z-index: 9999;
    }}
    .avatar {{
        width:200px; height:200px;
        border-radius:50%;
        background:linear-gradient(135deg,#8ec5fc,#e0c3fc);
        position:relative;
    }}
    .eye {{
        position:absolute;
        top:60px;
        width:25px; height:25px;
        border-radius:50%;
        background:black;
    }}
    .eye.left {{ left:50px; }}
    .eye.right {{ right:50px; }}
    .mouth {{
        position:absolute;
        bottom:50px;
        left:50%;
        transform:translateX(-50%);
        width:60px; height:15px;
        border-radius:7px;
        background:black;
    }}
    </style>

    <div id="overlay_{key}">
        <div class="avatar">
            <div class="eye left"></div>
            <div class="eye right"></div>
            <div class="mouth" id="mouth_{key}"></div>
        </div>
    </div>

    <script>
    let currentUtterance_{key} = null;
    let mouthInterval_{key} = null;

    function openOverlay_{key}() {{
        document.getElementById("overlay_{key}").style.display = "flex";
        speakWithAvatar_{key}();
    }}

    function closeOverlay_{key}() {{
        document.getElementById("overlay_{key}").style.display = "none";
    }}

    function speakWithAvatar_{key}() {{
        if (currentUtterance_{key}) {{
            speechSynthesis.cancel();
        }}

        currentUtterance_{key} = new SpeechSynthesisUtterance("{clean_text}");
        currentUtterance_{key}.rate = 0.9;
        currentUtterance_{key}.pitch = 1.0;

        const voices = speechSynthesis.getVoices();
        const preferred = voices.find(v => v.lang.startsWith("en"));
        if (preferred) currentUtterance_{key}.voice = preferred;

        const mouth = document.getElementById("mouth_{key}");
        mouthInterval_{key} = setInterval(() => {{
            mouth.style.height = (mouth.style.height === "15px") ? "40px" : "15px";
        }}, 200);

        speechSynthesis.speak(currentUtterance_{key});

        currentUtterance_{key}.onend = function() {{
            clearInterval(mouthInterval_{key});
            mouth.style.height = "15px";
            closeOverlay_{key}();
        }};
    }}

    {auto_play_script}
    </script>
    """


# Show chat history
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            st.components.v1.html(
                avatar_overlay_html(
                    msg["content"], i,
                    auto_play=(st.session_state.just_responded and i == len(st.session_state.messages)-1)
                ),
                height=0
            )

# Input bar (chat + mic button)
cols = st.columns([8, 1])
with cols[0]:
    user_input = st.chat_input("Message Gemini...")
with cols[1]:
    mic_clicked = st.button("🎤", use_container_width=True)

# Process text input
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            r = requests.post(f"{API_URL}/chat", json={"message": user_input})
            response = r.json().get("assistant", "Error: no response")
        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.just_responded = True
        st.components.v1.html(
            avatar_overlay_html(response, len(st.session_state.messages)-1, auto_play=True),
            height=0
        )
    st.rerun()

# Mic simulation (dummy trigger)
if mic_clicked:
    st.toast("🎤 Mic clicked (avatar speaking)...", icon="🎤")
    fake_voice_input = "Hello, I am speaking via mic!"
    st.session_state.messages.append({"role": "user", "content": fake_voice_input})
    r = requests.post(f"{API_URL}/chat", json={"message": fake_voice_input})
    response = r.json().get("assistant", "Error: no response")
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.session_state.just_responded = True
    st.rerun()
