import os
import streamlit as st
import speech_recognition as sr
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.schema import HumanMessage, SystemMessage
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
import threading
import queue
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ---------------- RAG HELPER ----------------
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=os.getenv("GOOGLE_API_KEY"))
vectorstore = None


def load_single_document(path: str):
    global vectorstore
    ext = path.split(".")[-1].lower()
    if ext == "pdf":
        loader = PyPDFLoader(path)
    elif ext in ["txt", "md"]:
        loader = TextLoader(path)
    elif ext in ["doc", "docx"]:
        loader = Docx2txtLoader(path)
    else:
        raise ValueError("Unsupported file type")

    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(splits, embeddings)


def query_document_or_global(query, chatbot):
    global vectorstore
    if vectorstore:
        docs = vectorstore.similarity_search(query, k=2)
        if docs:
            context = "\n".join([d.page_content for d in docs])
            messages = [
                SystemMessage(content=f"You are a helpful AI assistant. Answer the user using this document context if relevant.\nContext:\n{context}"),
                HumanMessage(content=query)
            ]
            try:
                response = chatbot.llm.invoke(messages)
                return response.content
            except Exception as e:
                return f"Error: {e}"
    # fallback global
    return chatbot.get_gemini_response(query)

# ---------------- VOICE BOT ----------------
class ContinuousVoiceChatbot:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.7
        )
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.is_listening = False
        self.voice_queue = queue.Queue()
        self.listening_thread = None

        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
        self.recognizer.energy_threshold = 4000
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8
        self.recognizer.phrase_threshold = 0.3

    def continuous_listen(self):
        while self.is_listening:
            try:
                with self.microphone as source:
                    audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=5)
                try:
                    text = self.recognizer.recognize_google(audio, language='en-US')
                    if text.strip() and len(text.strip()) > 2:
                        self.voice_queue.put(text)
                except sr.UnknownValueError:
                    continue
                except sr.RequestError as e:
                    self.voice_queue.put(f"Error: {e}")
            except sr.WaitTimeoutError:
                continue
            except Exception as e:
                if self.is_listening:
                    self.voice_queue.put(f"Listening error: {e}")
                break

    def start_continuous_listening(self):
        if not self.is_listening:
            self.is_listening = True
            self.listening_thread = threading.Thread(
                target=self.continuous_listen, daemon=True
            )
            self.listening_thread.start()

    def stop_continuous_listening(self):
        self.is_listening = False
        if self.listening_thread and self.listening_thread.is_alive():
            self.listening_thread.join(timeout=1)

    def get_voice_input(self):
        try:
            return self.voice_queue.get_nowait()
        except queue.Empty:
            return None

    def get_gemini_response(self, user_input):
        try:
            messages = [
                SystemMessage(content="You are a helpful AI assistant. Provide clear, concise, and friendly responses."),
                HumanMessage(content=user_input)
            ]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return f"Error: {e}"

# ---------------- AVATAR ----------------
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

# ---------------- MAIN ----------------
def main():
    st.set_page_config(page_title="ChatGPT-style Voice Chat", page_icon="🎙️", layout="centered")

    st.title("🤖 Chat with Gemini (Voice + Doc Enabled)")

    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Please set GOOGLE_API_KEY in your .env")
        st.stop()

    # ---- load document from backend path ----
    doc_path = os.getenv("DOC_PATH")  # set this in backend/env
    if doc_path and vectorstore is None:
        try:
            load_single_document(doc_path)
            st.sidebar.success(f"📄 Document loaded: {os.path.basename(doc_path)}")
        except Exception as e:
            st.sidebar.error(f"Failed to load document: {e}")

    if "chatbot" not in st.session_state:
        st.session_state.chatbot = ContinuousVoiceChatbot()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "just_responded" not in st.session_state:
        st.session_state.just_responded = False
    if "mic_active" not in st.session_state:
        st.session_state.mic_active = False

    # Display chat history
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

    # Input bar (chat + mic)
    cols = st.columns([8, 1])
    with cols[0]:
        user_input = st.chat_input("Message Gemini...")
    with cols[1]:
        mic_label = "🛑" if st.session_state.mic_active else "🎤"
        if st.button(mic_label, use_container_width=True, key="mic_button"):
            st.session_state.mic_active = not st.session_state.mic_active
            if st.session_state.mic_active:
                st.session_state.chatbot.start_continuous_listening()
            else:
                st.session_state.chatbot.stop_continuous_listening()
            st.rerun()

    # Voice input if active
    voice_input = None
    if st.session_state.mic_active and not st.session_state.just_responded:
        voice_input = st.session_state.chatbot.get_voice_input()
        if voice_input:
            st.toast(f"🎤 Heard: {voice_input}", icon="🎤")
            user_input = voice_input

    # Process input
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                response = query_document_or_global(user_input, st.session_state.chatbot)
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.session_state.just_responded = True
            st.components.v1.html(
                avatar_overlay_html(response, len(st.session_state.messages)-1, auto_play=True),
                height=0
            )
        st.rerun()

    if st.session_state.just_responded:
        st.session_state.just_responded = False

    if st.session_state.mic_active and not st.session_state.just_responded:
        time.sleep(2)
        st.rerun()


if __name__ == "__main__":
    main()
