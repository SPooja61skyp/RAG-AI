import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf.errors import EmptyFileError

def load_pdfs_safely(directory_path):
    """Load PDFs with comprehensive error handling"""
    documents = []
    failed_files = []
    
    pdf_files = list(Path(directory_path).glob("*.pdf"))
    
    if not pdf_files:
        print(f"❌ No PDF files found in {directory_path}")
        return documents
    
    print(f"📁 Found {len(pdf_files)} PDF files")
    
    for pdf_file in pdf_files:
        try:
            file_size = pdf_file.stat().st_size
            if file_size == 0:
                print(f"⚠️  Skipping empty file: {pdf_file.name}")
                failed_files.append((pdf_file.name, "Empty file (0 bytes)"))
                continue
            
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()
            
            if docs:
                documents.extend(docs)
                print(f"✅ Loaded: {pdf_file.name} ({len(docs)} pages)")
            else:
                print(f"⚠️  No content: {pdf_file.name}")
                failed_files.append((pdf_file.name, "No extractable content"))
                
        except EmptyFileError:
            print(f"❌ Corrupted: {pdf_file.name}")
            failed_files.append((pdf_file.name, "Empty or corrupted PDF"))
            
        except Exception as e:
            print(f"❌ Error: {pdf_file.name} - {str(e)[:50]}")
            failed_files.append((pdf_file.name, str(e)[:50]))
    
    print(f"\n{'='*60}")
    print(f"✅ Successfully loaded: {len(documents)} pages from {len(pdf_files) - len(failed_files)} files")
    
    if failed_files:
        print(f"\n❌ Failed files ({len(failed_files)}):")
        for filename, error in failed_files:
            print(f"   • {filename}: {error}")
    print(f"{'='*60}\n")
    
    return documents


def create_vector_database(documents, persist_directory="chroma_db"):
    """Create and persist vector database"""
    
    print("📝 Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    
    print("\n🔧 Creating embeddings (this may take a few minutes)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    print("💾 Creating vector database...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    print(f"✅ Vector database created and saved to '{persist_directory}'")
    print(f"📊 Total chunks in database: {vectordb._collection.count()}")
    
    return vectordb


if __name__ == "__main__":
    # Path to your PDF directory
    PDF_DIRECTORY = r"C:\Users\POOJA S\OneDrive\Pictures\rag\data"
    CHROMA_DB_DIR = "chroma_db"
    
    print("🚀 Starting PDF ingestion pipeline...\n")
    
    # Step 1: Load PDFs
    raw_documents = load_pdfs_safely(PDF_DIRECTORY)
    
    if not raw_documents:
        print("⛔ No documents loaded. Please check your PDF files and try again.")
        exit(1)
    
    print(f"✅ Ready to process {len(raw_documents)} document pages\n")
    
    # Step 2: Create vector database
    try:
        vectordb = create_vector_database(raw_documents, CHROMA_DB_DIR)
        print("\n🎉 SUCCESS! Database is ready for use.")
        print(f"👉 Run 'python chatbot.py' to start chatting with your documents!")
        
    except Exception as e:
        print(f"\n❌ Error creating database: {str(e)}")
        exit(1)
        