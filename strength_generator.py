import faiss
import fitz 
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

# KEY
from dotenv import load_dotenv
import os
load_dotenv()

OPEN_API_KEY = os.getenv('OPEN_API_KEY')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
genai.configure(api_key=GEMINI_API_KEY)


# EXAMPLE USAGE =========================
pdf_path = "XXX.pdf"
job_id = ''

import strength_generator
strength_generator = strength_generator.StrengthGenerator()
print(strength_generator.process(pdf_path, job_id))
# =======================================



class StrengthGenerator():

    def __init__(self):

        # build_vector_store

        self.chunk_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.vector_index = None        

    def process(self, pdf_path, job_id):
        # 1. 讀取履歷 PDF
        resume_text = self.read_pdf_text(pdf_path)

        # 2. 分段資料分段 Chunking 與向量化 Embedding & Indexing
        resume_chunks = self.auto_chunk_text(resume_text, chunk_size=256, overlap=50)
        self.build_vector_store(resume_chunks)

        # 3. 爬取 104 職缺
        job_text = self.get_104_job(job_id)
        job_chunks = self.auto_chunk_text(job_text, chunk_size=256, overlap=20)

        # 4. LLM 生成優勢建議
        suggestion = self.generate_strengths(resume_chunks, job_chunks)

        return suggestion

    # ---------- 1. 讀取履歷 PDF ----------
    def read_pdf_text(self, pdf_path):
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        return text

    # ---------- 2. 分段資料分段 Chunking 與向量化 Embedding & Indexing ----------
    def chunk_text(self, text, chunk_size=300):
        sentences = text.split('\n')
        chunks, chunk = [], ""
        for s in sentences:
            if len(chunk) + len(s) < chunk_size:
                chunk += s + " "
            else:
                chunks.append(chunk.strip())
                chunk = s
        if chunk:
            chunks.append(chunk)
        return chunks

    def auto_chunk_text(self, text, chunk_size=300, overlap=50):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,  # 讓上下文保留一點重疊
            separators=["\n\n", "\n", "。", "，", " "]
        )
        chunks = splitter.split_text(text)
        return chunks

    def build_vector_store(self, chunks):
        embeddings = self.chunk_model.encode(chunks)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(np.array(embeddings).astype('float32'))
        self.vector_index = index


    # ---------- 3. 爬取 104 職缺 ----------
    def get_104_job(self, job_id):
        api_url = f"https://www.104.com.tw/job/ajax/content/{job_id}"
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": api_url
        }
        res = requests.get(api_url, headers=headers)
        data = res.json()
        return data["data"]["jobDetail"]["jobDescription"]

    # ---------- 4. 匹配履歷內容 Retrieval ----------
    def retrieve_related(self, resume_chunks, job_text, top_k=5):
        query_vec = self.chunk_model.encode([job_text])
        D, I = self.vector_index.search(np.array(query_vec).astype('float32'), top_k)
        return [resume_chunks[i] for i in I[0]]

    # ------------------ 5. LLM 生成優勢建議 ------------------
    def generate_strengths(self, resume_chunks, job_chunks):

        # 將職缺每段分別去檢索最相關履歷段落
        matched_resume = []
        for jc in job_chunks:
            matched = self.retrieve_related(resume_chunks, jc, top_k=2)
            matched_resume.extend(matched)
        
        matched_resume_text = "\n".join(list(set(matched_resume)))  # 去重

        prompt = f"""
            你是一位專業職涯顧問。
            以下是候選人的履歷片段和職缺工作內容。
            請精簡分析，幫我整理成 **面試口語化、重點清楚的亮點**，方便我在面試中強調：

            要求：
            - 每個亮點 1~2 句話
            - 只列出最符合職缺的 3~5 個優勢
            - 用條列式呈現
            - 強調可呼應職缺需求的技能與經驗

            --- 履歷片段 ---
            {matched_resume_text}

            --- 職缺內容 ---
            {"\n".join(job_chunks)}
            """
        
        model = genai.GenerativeModel(model_name="gemini-2.5-flash")  # 設定 Gemini AI
        response = model.generate_content(prompt)
        response_text = response.candidates[0].content.parts[0].text

        return response_text
