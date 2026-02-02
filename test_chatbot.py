#!/usr/bin/env python3
"""
Direct chatbot test script - no server required.
Tests the RAG workflow by running queries directly in the terminal.
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

print("\n" + "="*70)
print("🤖 TechGear RAG Chatbot - Terminal Test")
print("="*70 + "\n")

# Import modules
print("📦 Loading modules...")
try:
    from config import NUM_PRODUCTS
    from products import generate_products, build_knowledge_base
    from embeddings import split_text_into_chunks, create_documents, init_chroma_collection
    from rag_chain import create_rag_responder
    from workflow import build_workflow
    print("✓ All modules loaded\n")
except Exception as e:
    print(f"✗ Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Initialize chatbot
print("⚙️  Initializing chatbot...")
try:
    # Generate products
    print(f"  • Generating {NUM_PRODUCTS} products...")
    products = generate_products(n=NUM_PRODUCTS)
    
    # Build knowledge base
    print("  • Building knowledge base...")
    kb_text = build_knowledge_base(products)
    
    # Split into chunks
    print("  • Splitting into chunks...")
    chunks = split_text_into_chunks(kb_text)
    print(f"    → Created {len(chunks)} chunks")
    
    # Create documents
    print("  • Creating documents...")
    docs = create_documents(chunks)
    
    # Initialize Chroma
    print("  • Initializing ChromaDB...")
    collection = init_chroma_collection(docs)
    
    # Create RAG responder
    print("  • Building RAG responder...")
    rag_fn = create_rag_responder(collection)
    
    # Build workflow
    print("  • Building LangGraph workflow...")
    graph = build_workflow(rag_fn)
    
    print("\n✓ Chatbot initialized successfully!\n")
except Exception as e:
    print(f"\n✗ Initialization failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Interactive test loop
print("="*70)
print("💬 Interactive Chat Mode (type 'quit' or 'exit' to stop)")
print("="*70)
print("\nExample queries:")
print("  • 'Hello'")
print("  • 'Tell me about smartwatches'")
print("  • 'What is your return policy?'")
print("  • 'How much does a power bank cost?'")
print("  • 'Help'")
print("  • 'Bye'")
print("\n" + "-"*70 + "\n")

while True:
    try:
        user_query = input("You: ").strip()
        
        if not user_query:
            continue
        
        if user_query.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye! Thanks for using TechGear Chatbot.\n")
            break
        
        # Run through workflow
        result = graph.run("classifier", {"query": user_query})
        
        response = result.get("response", "No response generated")
        
        # Format response output
        if len(response) > 500:
            print(f"\nBot: {response[:500]}...\n")
        else:
            print(f"\nBot: {response}\n")
        
        print("-"*70 + "\n")
        
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted. Goodbye!\n")
        break
    except Exception as e:
        print(f"\n✗ Error: {e}\n")

print("="*70 + "\n")
