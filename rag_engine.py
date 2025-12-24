from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

class RAGEngine:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.llm = ChatOllama(model="llama3", temperature=0)
        self.vector_db = None

    def process_pdf(self, file_path):
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        self.vector_db = Chroma.from_documents(chunks, self.embeddings)
        return "Indexed successfully!"

    def query(self, question):
        if not self.vector_db:
            return "Please upload a document first."
        qa_chain = RetrievalQA.from_chain_type(
            self.llm, 
            retriever=self.vector_db.as_retriever(search_kwargs={"k": 3})
        )
        return qa_chain.invoke(question)["result"]