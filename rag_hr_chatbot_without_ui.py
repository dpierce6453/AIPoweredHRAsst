"""
RAG HR Chatbot (CPU-only, Transformers + FAISS, Phi-3 mini)
- Loads your HR PDF(s)
- Splits & embeds with sentence-transformers
- Builds/loads a FAISS index on disk
- Uses a local HF model (Phi-3-mini-4k-instruct) on CPU
- Includes correct prompt->string conversion and a wrapper that returns text
"""

import os
from pathlib import Path
from typing import Dict

# LangChain core + community
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Transformers (CPU)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

try:
    from transformers import BitsAndBytesConfig
    _HAS_BNB = True
except ImportError:
    _HAS_BNB = False

# ----------------------------
# CONFIG — update these paths
# ----------------------------
PDF_PATH = r"C:\Users\dan.pierce\source\Python\AIPoweredHRAsst\1728286846_the_nestle_hr_policy_pdf_2012.pdf"  # or folder; will ingest all PDFs inside
INDEX_DIR = r"C:\Users\dan.pierce\source\Python\AIPoweredHRAsst\FAISSIndex"
HF_MODEL_DIR = r"C:\models\Phi-3-mini-4k-instruct"  # run: huggingface-cli download microsoft/Phi-3-mini-4k-instruct --local-dir C:\models\Phi-3-mini-4k-instruct --local-dir-use-symlinks False

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # fast + reliable for RAG
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 5

# Generation (keep modest for CPU)
MAX_NEW_TOKENS = 384
TEMPERATURE = 0.2
TOP_P = 0.95


# ----------------------------
# Helpers: ingest & index
# ----------------------------
def _load_docs(pdf_path: str):
    p = Path(pdf_path)
    docs = []
    if p.is_dir():
        for f in sorted(p.glob("*.pdf")):
            docs.extend(PyPDFLoader(str(f)).load())
    else:
        docs = PyPDFLoader(str(p)).load()
    return docs


def build_or_load_index(pdf_path: str, index_dir: str) -> FAISS:
    index_path = Path(index_dir)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    if index_path.exists():
        print(f"Loading existing FAISS index from: {index_dir}")
        return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)

    print(f"Building FAISS index at: {index_dir}")
    docs = _load_docs(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    vs = FAISS.from_documents(chunks, embeddings)
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    vs.save_local(index_dir)
    return vs


# ----------------------------
# CPU-only HF pipeline
# ----------------------------
def make_llm_pipeline():
    """
    Automatically pick GPU if available, else CPU.
    Uses 4-bit quantization if bitsandbytes is installed and GPU is present.
    """
    print(f"Loading model from: {HF_MODEL_DIR}")

    kwargs = {}
    device_map = "auto"

    if torch.cuda.is_available():
        print("CUDA GPU detected — loading model on GPU.")
        # choose BF16 if GPU supports it, else FP16
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs["dtype"] = dtype
        if _HAS_BNB:
            print("bitsandbytes found — using 4-bit quantization.")
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
    else:
        print("No GPU detected — loading model on CPU.")
        device_map = {"": "cpu"}
        kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL_DIR,
        device_map=device_map,
        trust_remote_code=False,
        **kwargs,
    )
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_DIR, use_fast=True)

    gen_pipe = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    return gen_pipe, tokenizer



class HFGenerationWrapper:
    """Wrap HF pipeline so LangChain can call it like an LLM and get back a string."""
    def __init__(self, pipe, tokenizer=None):
        self.pipe = pipe
        self.tokenizer = tokenizer

    def __call__(self, prompt: str) -> str:
        out = self.pipe(prompt)
        text = out[0]["generated_text"]
        if text.startswith(prompt):
            return text[len(prompt):].strip()
        return text.strip()


# ----------------------------
# Prompt
# ----------------------------
SYSTEM_PROMPT = """You are an HR policy assistant for employees.
Use ONLY the provided context to answer questions about HR policies.
If the answer is not in the context, say you don’t know and suggest contacting HR.
Be concise and, when available in context, mention page numbers or section titles.
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "Employee question: {question}\n\nRelevant context:\n{context}\n\nAnswer clearly:")
    ]
)


def format_docs(docs):
    out = []
    for d in docs:
        meta = d.metadata or {}
        page = meta.get("page", None)
        head = f"[page {page}] " if page is not None else ""
        out.append(f"{head}{d.page_content.strip()}")
    return "\n\n---\n\n".join(out)


# ----------------------------
# Chat memory (per session)
# ----------------------------
store: Dict[str, ChatMessageHistory] = {}


def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


# ----------------------------
# Main CLI
# ----------------------------
def main():
    # 1) Build/load index & retriever
    vs = build_or_load_index(PDF_PATH, INDEX_DIR)
    retriever = vs.as_retriever(search_kwargs={"k": TOP_K})

    # 2) LLM
    gen_pipe, tokenizer = make_llm_pipeline()
    llm = HFGenerationWrapper(gen_pipe, tokenizer)

    # 3) Compose RAG chain (IMPORTANT: convert prompt to string before LLM)
    # Compose RAG chain (fixed)


    rag_chain = (
        {
            # make sure retriever gets just the question text
            "context": lambda x: format_docs(retriever.invoke(x["question"])),
            "question": lambda x: x["question"],
            "chat_history": lambda x: x["chat_history"],
        }
        | PROMPT
        | (lambda msgs: msgs.to_string())  # convert prompt to string
        | llm
        | StrOutputParser()
    )

    conversational_rag = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history",
    )

    session_id = "employee-session-1"
    print("HR RAG (CPU) ready. Ask a question (type 'exit' to quit).")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        answer = conversational_rag.invoke(
            {"question": q},
            config={"configurable": {"session_id": session_id}},
        )
        print(f"\nAssistant:\n{answer}")

if __name__ == "__main__":
    main()
