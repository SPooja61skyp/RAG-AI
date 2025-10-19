import gradio as gr
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

print("🔧 Loading embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

print("📂 Loading database...")
vectordb = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever = vectordb.as_retriever(search_kwargs={"k": 3})

print(f"✅ Ready! Database has {vectordb._collection.count()} chunks\n")


def answer_question(message, history):
    """Simple retrieval-only chatbot"""
    if not message or message.strip() == "":
        return "Please ask a question!"
    
    try:
        print(f"\n🔍 Question: {message}")
        
        # Get relevant documents
        docs = retriever.invoke(message)
        
        if not docs:
            return "❌ No relevant information found in the document."
        
        # Create answer from the most relevant passages
        response = "Based on the document:\n\n"
        
        for i, doc in enumerate(docs[:3], 1):
            page = doc.metadata.get('page', '?')
            content = doc.page_content[:300]
            response += f"**From Page {page}:**\n{content}\n\n"
        
        print("✅ Answer provided")
        return response
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return f"Error: {str(e)}"


# Gradio interface
demo = gr.ChatInterface(
    fn=answer_question,
    title="📄 PDF Question Answering",
    description="Ask questions about the Attention paper",
    examples=[
        "What is attention?",
        "Explain transformer",
        "What are the contributions?"
    ]
)

if __name__ == "__main__":
    print("\n🚀 Starting server at http://127.0.0.1:7861\n")
    demo.launch(server_name="127.0.0.1", server_port=7861, inbrowser=True)