

# Add this at the top of your imports
import streamlit as st
from transformers import MarianTokenizer, MarianMTModel
from langdetect import detect
import re
import fitz  # PyMuPDF
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Page setup
st.set_page_config(page_title="Translator & Company Chooser", layout="centered")

# Session state defaults
for key in ['setup_complete', 'name', 'sector', 'company', 'last_translation', 'pdf_original_text', 'translated_text', 'translation_direction']:
    if key not in st.session_state:
        st.session_state[key] = "" if key in ['name', 'sector', 'company', 'last_translation', 'pdf_original_text', 'translated_text', 'translation_direction'] else False

# Load models
@st.cache_resource
def load_models():
    en_zh_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
    en_zh_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
    zh_en_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
    zh_en_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
    return en_zh_tokenizer, en_zh_model, zh_en_tokenizer, zh_en_model

en_zh_tokenizer, en_zh_model, zh_en_tokenizer, zh_en_model = load_models()

# Helpers
def is_chinese(text): return re.search(r'[\u4e00-\u9fff]', text) is not None
def is_english(text): return sum(c.isascii() and c.isalpha() for c in text) / max(len(text), 1) > 0.6

def translate(text: str):
    try:
        lang = detect(text)
    except:
        return "Could not detect language.", ""

    if is_chinese(text) or lang.startswith("zh"):
        tokenizer, model = zh_en_tokenizer, zh_en_model
        direction = "ZH → EN"
    elif is_english(text) or lang == "en":
        tokenizer, model = en_zh_tokenizer, en_zh_model
        direction = "EN → ZH"
    else:
        return f"Unsupported language: {lang}", ""

    sentences = re.split(r'(?<=[\u3002\uff01\uff1f!?\.])', text)
    chunks, current_chunk, max_tokens = [], "", 450
    for sentence in sentences:
        tokens = tokenizer(current_chunk + sentence, return_tensors="pt", truncation=False)
        if tokens['input_ids'].shape[1] > max_tokens:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                chunks.append(sentence.strip())
                current_chunk = ""
        else:
            current_chunk += sentence
    if current_chunk:
        chunks.append(current_chunk.strip())

    translations = []
    for chunk in chunks:
        inputs = tokenizer([chunk], return_tensors="pt", padding=True, truncation=True)
        translated = model.generate(**inputs)
        translations.append(tokenizer.decode(translated[0], skip_special_tokens=True))
    return " ".join(translations), direction

def simple_bot_reply(translated_text):
    lower = translated_text.lower()
    if "hello" in lower: return "Hi there! How can I help you today?"
    if "meeting" in lower: return "We'll schedule the meeting shortly!"
    if "thank" in lower: return "You're very welcome!"
    return "Thanks for your message! We'll respond soon."

# --------------------------
# Only show this block BEFORE setup
# --------------------------
if not st.session_state.setup_complete:
    st.title("Company Collaboration Chooser")
    st.session_state.name = st.text_input("What is your name?", value=st.session_state.name)
    dic = {
        "Games": ["Nintendo", "Riot Games", "Netease"],
        "Cars": ["Mercedes", "Lamborghini", "Rolls Royce"],
        "Technology": ["Logitech", "Pulsar", "Razer"],
        "Watches": ["Rolex", "Omega", "Grand Seiko"]
    }
    st.session_state.sector = st.selectbox("Select a sector:", list(dic.keys()))
    st.session_state.company = st.selectbox(f"Choose a company in {st.session_state.sector}:", dic[st.session_state.sector])
    if st.button("Confirm and Proceed to Translator"):
        if st.session_state.name.strip() == "":
            st.warning("Please enter your name.")
        else:
            st.session_state.setup_complete = True
            st.rerun()

# --------------------------
# Only show this block AFTER setup
# --------------------------
if st.session_state.setup_complete:
    st.title("AI Translator Chat")
    st.success(f"Welcome {st.session_state.name}! You're collaborating with **{st.session_state.company}** in the **{st.session_state.sector}** sector.")
    if st.button("Go Back to Company Selection"):
        st.session_state.setup_complete = False
        st.rerun()

    user_input = st.text_area("Send a message (EN/中文):", height=150)

    if st.button("Translate and Chat"):
        if user_input.strip() == "":
            st.warning("Please enter a message.")
        else:
            translated, direction = translate(user_input)
            if translated:
                reply = simple_bot_reply(translated)
                st.session_state.last_translation = (user_input, translated, direction, reply)
                st.markdown(f"**Translated ({direction}):** {translated}")
                st.markdown(f"**Bot Reply:** {reply}")
            else:
                st.error("Translation failed.")
                
    if st.session_state.last_translation:
        original, translated, direction, bot_reply = st.session_state.last_translation
        
        # Create two columns for the download buttons
        col1, col2 = st.columns(2)
        
        with col1:
            # Download original text
            try:
                pdf_buffer = io.BytesIO()
                c = canvas.Canvas(pdf_buffer, pagesize=letter)
                width, height = letter
                margin, y, line_height = 40, height - 40, 14
    
                c.setFont("Helvetica-Bold", 12)
                c.drawString(margin, y, "Original Text:")
                y -= line_height
                
                def draw_wrapped_text(text, canvas_obj, x, y, max_width, line_height):
                    canvas_obj.setFont("Helvetica", 11)
                    for paragraph in text.split('\n'):
                        line = ''
                        for word in paragraph.split():
                            test_line = line + word + ' '
                            if canvas_obj.stringWidth(test_line, "Helvetica", 11) < max_width:
                                line = test_line
                            else:
                                canvas_obj.drawString(x, y, line.strip())
                                y -= line_height
                                line = word + ' '
                        if line:
                            canvas_obj.drawString(x, y, line.strip())
                            y -= line_height
                    return y
    
                y = draw_wrapped_text(original, c, margin, y, width - 2 * margin, line_height)
                c.showPage()
                c.save()
                pdf_buffer.seek(0)
    
                st.download_button(
                    label="📄 Download Original Text",
                    data=pdf_buffer,
                    file_name="chat_original_text.pdf",
                    mime="application/pdf"
                )
            except Exception as e:
                st.error(f"PDF creation failed: {e}")
    
        with col2:
            # Download translated text with Chinese font handling
            try:
                # Try common Chinese fonts
                chinese_fonts = [
                    ('SimSun', 'SimSun.ttf'),
                    ('MSYH', 'msyh.ttf'),
                    ('SimHei', 'simhei.ttf'),
                    ('STKaiti', 'STKAITI.TTF'),
                    ('STSong', 'STSONG.TTF'),
                    ('Arial Unicode MS', 'ARIALUNI.TTF')
                ]
                
                registered_font = None
                for font_name, font_file in chinese_fonts:
                    try:
                        pdfmetrics.registerFont(TTFont(font_name, font_file))
                        registered_font = font_name
                        break
                    except:
                        continue
                
                if not registered_font:
                    st.warning("""
                    **Chinese font not found** - To properly display Chinese characters:
                    1. Install a Chinese font like SimSun or Microsoft YaHei
                    2. Or upload a TTF Chinese font file below
                    """)
                    
                    uploaded_font = st.file_uploader("Upload a Chinese TTF font file", type=['ttf'])
                    if uploaded_font:
                        try:
                            with open("temp_chinese_font.ttf", "wb") as f:
                                f.write(uploaded_font.getvalue())
                            pdfmetrics.registerFont(TTFont('CustomChinese', 'temp_chinese_font.ttf'))
                            registered_font = 'CustomChinese'
                            st.success("Custom font loaded successfully!")
                        except Exception as e:
                            st.error(f"Failed to load custom font: {e}")
                            registered_font = None
                
                pdf_buffer = io.BytesIO()
                c = canvas.Canvas(pdf_buffer, pagesize=letter)
                width, height = letter
                margin, y, line_height = 40, height - 40, 14
    
                c.setFont("Helvetica-Bold", 12)
                c.drawString(margin, y, f"Translated Text ({direction}):")
                y -= line_height
                
                if "→ ZH" in direction:
                    if not registered_font:
                        st.error("Cannot generate PDF with Chinese characters - no Chinese font available")
                    else:
                        def draw_chinese_text(text, canvas_obj, x, y, line_height):
                            font_to_use = registered_font if registered_font else "Helvetica"
                            canvas_obj.setFont(font_to_use, 11)
                            for char in text:
                                if char == '\n':
                                    y -= line_height
                                    x = margin
                                    continue
                                canvas_obj.drawString(x, y, char)
                                x += 11  # Approximate character width
                                if x > width - margin:
                                    x = margin
                                    y -= line_height
                            return y
                        y = draw_chinese_text(translated, c, margin, y, line_height)
                else:
                    def draw_wrapped_text(text, canvas_obj, x, y, max_width, line_height):
                        canvas_obj.setFont("Helvetica", 11)
                        for paragraph in text.split('\n'):
                            line = ''
                            for word in paragraph.split():
                                test_line = line + word + ' '
                                if canvas_obj.stringWidth(test_line, "Helvetica", 11) < max_width:
                                    line = test_line
                                else:
                                    canvas_obj.drawString(x, y, line.strip())
                                    y -= line_height
                                    line = word + ' '
                            if line:
                                canvas_obj.drawString(x, y, line.strip())
                                y -= line_height
                        return y
                    y = draw_wrapped_text(translated, c, margin, y, width - 2 * margin, line_height)
    
                c.showPage()
                c.save()
                pdf_buffer.seek(0)
    
                st.download_button(
                    label="📄 Download Translated Text",
                    data=pdf_buffer,
                    file_name="chat_translated_text.pdf",
                    mime="application/pdf"
                )
            except Exception as e:
                st.error(f"PDF creation failed: {e}")


    
    # PDF translation
    st.header("Translate a PDF Document")
    uploaded_file = st.file_uploader("Upload a PDF file to translate:", type=["pdf"])
    if uploaded_file:
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        original_text = "\n".join([page.get_text() for page in doc])
        st.session_state["pdf_original_text"] = original_text
    
    if "pdf_original_text" in st.session_state and st.session_state.pdf_original_text is not None:
        st.subheader("Extracted Text")
        st.text_area("Original PDF Text", st.session_state["pdf_original_text"], height=300, key="original_text_area")
    
        if st.button("Translate PDF Text"):
            translated_text, direction = translate(st.session_state["pdf_original_text"])
            st.session_state.translated_text = translated_text
            st.session_state.translation_direction = direction
            st.session_state.last_translation = (
                st.session_state["pdf_original_text"],
                translated_text,
                direction,
                simple_bot_reply(translated_text)
            )
    
        if st.session_state.translated_text:
            st.subheader(f"Translated Text ({st.session_state.translation_direction})")
            st.text_area("Translated PDF Text", st.session_state.translated_text, height=300, key="translated_text_area")
            
# In the PDF download section, replace with:

if 'last_translation' in st.session_state and st.session_state.last_translation:
    original, translated, direction, bot_reply = st.session_state.last_translation
    
    # Create two columns for the download buttons
    col1, col2 = st.columns(2)
    
    with col1:
        # Download original text
        try:
            pdf_buffer = io.BytesIO()
            c = canvas.Canvas(pdf_buffer, pagesize=letter)
            width, height = letter
            margin, y, line_height = 40, height - 40, 14

            def draw_wrapped_text(text, canvas_obj, x, y, max_width, line_height):
                canvas_obj.setFont("Helvetica", 11)
                for paragraph in text.split('\n'):
                    line = ''
                    for word in paragraph.split():
                        test_line = line + word + ' '
                        if canvas_obj.stringWidth(test_line, "Helvetica", 11) < max_width:
                            line = test_line
                        else:
                            canvas_obj.drawString(x, y, line.strip())
                            y -= line_height
                            line = word + ' '
                    if line:
                        canvas_obj.drawString(x, y, line.strip())
                        y -= line_height
                return y

            c.setFont("Helvetica-Bold", 12)
            c.drawString(margin, y, "Original Text:")
            y -= line_height
            y = draw_wrapped_text(original, c, margin, y, width - 2 * margin, line_height)

            c.showPage()
            c.save()
            pdf_buffer.seek(0)

            st.download_button(
                label="📄 Download Original Text",
                data=pdf_buffer,
                file_name="original_text.pdf",
                mime="application/pdf"
            )
        except Exception as e:
            st.error(f"PDF creation failed: {e}")

    with col2:
        # Download translated text with robust Chinese font handling
        try:
            # Try common Chinese fonts that might be available
            chinese_fonts = [
                ('SimSun', 'SimSun.ttf'),
                ('MSYH', 'msyh.ttf'),
                ('SimHei', 'simhei.ttf'),
                ('STKaiti', 'STKAITI.TTF'),
                ('STSong', 'STSONG.TTF'),
                ('Arial Unicode MS', 'ARIALUNI.TTF')
            ]
            
            registered_font = None
            for font_name, font_file in chinese_fonts:
                try:
                    pdfmetrics.registerFont(TTFont(font_name, font_file))
                    registered_font = font_name
                    break
                except:
                    continue
            
            if not registered_font:
                st.warning("""
                **Chinese font not found** - To properly display Chinese characters:
                1. Install a Chinese font like SimSun or Microsoft YaHei
                2. Or upload a TTF Chinese font file below
                """)
                
                uploaded_font = st.file_uploader("Upload a Chinese TTF font file", type=['ttf'])
                if uploaded_font:
                    try:
                        with open("temp_chinese_font.ttf", "wb") as f:
                            f.write(uploaded_font.getvalue())
                        pdfmetrics.registerFont(TTFont('CustomChinese', 'temp_chinese_font.ttf'))
                        registered_font = 'CustomChinese'
                        st.success("Custom font loaded successfully!")
                    except Exception as e:
                        st.error(f"Failed to load custom font: {e}")
                        #Instead of return, we'll just continue with Helvetica
                        registered_font = None
            
            pdf_buffer = io.BytesIO()
            c = canvas.Canvas(pdf_buffer, pagesize=letter)
            width, height = letter
            margin, y, line_height = 40, height - 40, 14

            def draw_chinese_text(text, canvas_obj, x, y, line_height):
                font_to_use = registered_font if registered_font else "Helvetica"
                canvas_obj.setFont(font_to_use, 11)
                for char in text:
                    if char == '\n':
                        y -= line_height
                        x = margin
                        continue
                    canvas_obj.drawString(x, y, char)
                    x += 11  # Approximate character width
                    if x > width - margin:
                        x = margin
                        y -= line_height
                return y

            c.setFont("Helvetica-Bold", 12)
            c.drawString(margin, y, f"Translated Text ({direction}):")
            y -= line_height
            
            if "→ ZH" in direction:
                if not registered_font:
                    st.error("Cannot generate PDF with Chinese characters - no Chinese font available")
                else:
                    y = draw_chinese_text(translated, c, margin, y, line_height)
            else:
                def draw_wrapped_text(text, canvas_obj, x, y, max_width, line_height):
                    canvas_obj.setFont("Helvetica", 11)
                    for paragraph in text.split('\n'):
                        line = ''
                        for word in paragraph.split():
                            test_line = line + word + ' '
                            if canvas_obj.stringWidth(test_line, "Helvetica", 11) < max_width:
                                line = test_line
                            else:
                                canvas_obj.drawString(x, y, line.strip())
                                y -= line_height
                                line = word + ' '
                        if line:
                            canvas_obj.drawString(x, y, line.strip())
                            y -= line_height
                    return y
                y = draw_wrapped_text(translated, c, margin, y, width - 2 * margin, line_height)

            c.showPage()
            c.save()
            pdf_buffer.seek(0)

            st.download_button(
                label="📄 Download Translated Text",
                data=pdf_buffer,
                file_name="translated_text.pdf",
                mime="application/pdf"
            )
        except Exception as e:
            st.error(f"PDF creation failed: {e}")