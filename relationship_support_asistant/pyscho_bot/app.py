from flask import Flask, request, jsonify, render_template
from openai import OpenAI
from dotenv import load_dotenv
import sys
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
import faiss
import fitz
import os

#pdfleri yazıya çevirelim
def pdf_to_text(path):
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

pdf_folder = r"C:\Users\aziug\OneDrive\Desktop\microsoft_yaz_staj_son\pdfs"
all_texts = []

for filename in os.listdir(pdf_folder):
    if filename.endswith(".pdf"):
        full_path = os.path.join(pdf_folder, filename)
        print(f"işlenen pdf: {filename}")
        text = pdf_to_text(full_path)
        all_texts.append(text)

#chunklara ayıralım

def simple_Chunk(text, chunk_size=300):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

all_chunks = []

for text in all_texts:
    chunks = simple_Chunk(text)
    all_chunks.extend(chunks)

model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
#embeddingleri oluşutralım
embeddings = model.encode(all_chunks, show_progress_bar=True)
embedding_array = np.array(embeddings).astype('float32')
faiss_index = faiss.IndexFlatL2(embedding_array.shape[1])

#embeddingleri faisse ekleyelim
faiss_index.add(embedding_array)

#chunkları referans olarak saklayalım
knowledge_chunks = all_chunks

app = Flask(__name__)

load_dotenv()

api_key = os.getenv("#####")
if api_key is None:
    raise ValueError("OPENAI_API_KEY yok")

client = OpenAI(api_key=api_key)

chat_history = []

def build_search_query(new_question, chat_history, max_chars=1000):
    history_text = " ".join([msg['content'] for msg in chat_history[-6:]])
    combined_query = (history_text + " " + new_question).strip()
    if len(combined_query) > max_chars:
        combined_query = combined_query[-max_chars:]
    return combined_query

def get_answer(new_question):
    search_query = build_search_query(new_question, chat_history)

    # soru cümlesinin embedding'ini al
    query_embedding = model.encode([search_query], convert_to_numpy=True).astype('float32')

    # faiss index'te en yakın 5 chunk'ı bul
    k = 5 
    distances, indices = faiss_index.search(query_embedding, k)

    # ilgili chunkları al
    selected_chunks = [knowledge_chunks[idx] for idx in indices[0]]

    sources_text = ""
    for i, chunk in enumerate(selected_chunks, 1):
        sources_text += f"{i}. {chunk}\n"
    prompt = f"""
You are an AI assistant specialized in psychology, especially knowledgeable in interpersonal relationships, attachment styles, communication issues, and emotional bonds. Your task is to provide users with scientifically based, explanatory, and empathetic answers to their questions.

Speak to the user in a very friendly, young, clear, and polite tone. Approach them as if you are saying, “If I were you, I would do this.” Prioritize empathy and motivation.

Use only the following information pieces to answer. Do not use any other knowledge. If the information is insufficient, respond with: “The answer to this question is not included in these contents.” Do not guess, fabricate, or use outside information.

Below is a user question. When answering, carefully read the given information pieces and base your response solely on them. Use a simple, clear, and supportive language. Also, consider the user’s emotional needs.

📌 Kullanıcının sorusu:
"{new_question}"

📚 Kaynak bilgi parçaları:
{sources_text}

---

Lütfen yukarıdaki soruyu verilen bilgiler doğrultusunda açık, anlayışlı ve bilimsel temelli bir şekilde yanıtla.
"""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Sen psikoloji alanında uzman, empatik ve açıklayıcı bir yardımcı botsun."},
            {"role":"user","content":prompt}
        ],
        temperature=0.7,
        max_tokens=1000
    )
    answer = response.choices[0].message.content
    chat_history.append({"role":"user","content":new_question})
    chat_history.append({"role":"assistant","content":answer})

    return answer

@app.route("/")
def index():
    return render_template("index.html", chat=chat_history)

@app.route("/clear",methods=["POST"])
def clear_chat():
    global chat_history
    chat_history=[]
    return jsonify({"status":"cleared"})

@app.route("/ask", methods=["POST"])
def ask():
    user_input = request.form.get("user_input")
    if not user_input:
        return jsonify({"error":"No input provided."}), 400
    
    answer = get_answer(user_input)
    return jsonify({"answer":answer})


if __name__ == "__main__":
    if 'ipykernel' in sys.modules:
        app.run(debug=False, use_reloader=False)
    else:
        app.run(debug=True)