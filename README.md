**IntelliAssist AI:** An AI-powered document assistant that allows users to upload documents, ask questions, generate summaries, and perform basic text analysis using Large Language Models and Retrieval-Augmented Generation (RAG).

**Features:**
1. Document Upload: Upload PDF, TXT, and DOCX files.
2. Document Processing: Extract, clean, and split document text into manageable chunks.
3. Semantic Search: Generate embeddings and retrieve relevant information using FAISS.
4. AI Chatbot: Ask questions and receive context-based answers using Google Gemini.
5. Source References: View the document sources used to generate responses.
6. Document Summarisation: Generate summaries of uploaded documents.
7. Sentiment Analysis: Analyse the sentiment of document text.
8. Keyword and Intent Analysis: Identify relevant keywords and basic text patterns.

**Technologies Used:**
1. Technologies Used
2. Python 3.12
3. Streamlit
4. Google Gemini API
5. Sentence Transformers
6. FAISS
7. Natural Language Processing (NLP)
8. VADER Sentiment Analysis

**Installation and Setup**
git clone https://github.com/mariarita11014/IntelliAssist-AI.git
cd IntelliAssist-AI

**Create a virtual environment**
python -m venv venv

**Activate the virtual environment**
venv\Scripts\activate

**Install dependencies**
pip install -r requirements.txt

**Configure the API key**
Create a .env file in the project root directory and add your Google Gemini API key using the environment variable name expected by modules/llm.py.

**Run the application**
streamlit run app.py

**Note:**
IntelliAssist AI requires an active internet connection for API-based language model operations. Response times may vary depending on API availability and network conditions.
