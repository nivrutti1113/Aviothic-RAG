"""
Vercel / Standard Python entrypoint for the RAG Chatbot
"""
from RAG_app import main

def handler(req=None, res=None):
    return "RAG Chatbot Application"

app = handler
application = handler

if __name__ == "__main__":
    main()
