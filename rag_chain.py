"""
RAG (Retrieval Augmented Generation) chain module.
Handles retrieval from ChromaDB and answer generation using Gemini.
"""

from typing import List, Optional
import math
import google.generativeai as genai

# (Removed LangChain LLM wrapper integration for lower latency.)

from config import RETRIEVAL_TOP_K, API_KEY

# Local import to allow reranking by embeddings
try:
    from embeddings import get_embedding_model
except Exception:
    get_embedding_model = None

# Configure the Generative AI API
if API_KEY:
    genai.configure(api_key=API_KEY)


def create_retriever(collection):
    """Create a retriever function from a Chroma collection.

    Args:
        collection: ChromaDB collection object

    Returns:
        Function that retrieves documents matching a query
    """

    def retrieve(query: str, n_results: int = RETRIEVAL_TOP_K):
        """Retrieve documents along with their ids and distances from Chroma.

        Returns a list of tuples: (document_text, doc_id, distance)
        """
        if collection is None:
            return []
        try:
            res = collection.query(query_texts=[query], n_results=n_results)
            docs = res.get("documents", [[]])[0]
            ids = res.get("ids", [[]])[0]
            dists = res.get("distances", [[]])[0]
            # zip into tuples (doc, id, distance)
            return list(zip(docs, ids, dists))
        except Exception as e:
            print(f"✗ Chroma retrieval failed: {e}")
            return []

    return retrieve


def create_rag_responder(collection):
    """Create a RAG responder function that retrieves context and generates answers.

    Args:
        collection: ChromaDB collection object

    Returns:
        Function that accepts a query and returns an answer
    """
    retriever = create_retriever(collection)

    def rag_answer(query: str, history: Optional[List[dict]] = None) -> str:
        """Generate answer to a query using RAG with LLM filtering.

        Args:
            query: User query

        Returns:
            Generated answer string
        """
        query_lower = query.lower()

        # Helper: parse simple timeframe mentions like 'one month', '30 days', 'within 2 weeks'
        def parse_timeframe(q: str) -> Optional[int]:
            import re
            # map small number words
            words = {
                'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
                'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
                'eleven': 11, 'twelve': 12
            }

            q = q.lower()
            # digit patterns: '30 days', '30-day'
            m = re.search(r"(\d+)\s*-?\s*(day|days|week|weeks|month|months)\b", q)
            if m:
                n = int(m.group(1))
                unit = m.group(2)
            else:
                # word-number patterns: 'one month'
                m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b\s*(day|days|week|weeks|month|months)\b", q)
                if m:
                    n = words.get(m.group(1), 0)
                    unit = m.group(2)
                else:
                    return None

            # convert to days (approx months=30 days)
            if unit.startswith('day'):
                return n
            if unit.startswith('week'):
                return n * 7
            if unit.startswith('month'):
                return n * 30
            return None
            # fallback


        # Keywords-based routing for common policy queries (these don't need LLM)
        
        # Special handling: if user asks for full product catalog/list, retrieve ALL products
        list_keywords = ["what products", "what all products", "catalog", "product list", "all products",
                         "show me all", "show products", "show catalog", "list all"]
        if any(kw in query_lower for kw in list_keywords):
            # Retrieve maximum products for catalog display
            raw = retriever(query, n_results=RETRIEVAL_TOP_K)
            if raw:
                # Don't filter, just get all top results and pass to LLM
                all_docs = [doc for doc, _id, dist in raw]
                context_text = "\n---\n".join(all_docs)
                prompt = (
                    f"Based on the product database below, provide a comprehensive list of ALL available products "
                    f"with their names, prices, and key features. Format as a bullet list.\n\n"
                    f"Database:\n{context_text}\n\n"
                    f"User query: {query}"
                )
                try:
                    response = genai.GenerativeModel("gemini-2.0-flash").generate_content(prompt)
                    return response.text if response else "No products found."
                except Exception as e:
                    print(f"✗ LLM error: {e}")
                    return f"Error retrieving catalog. Please contact support@techgear.com"
            return "No products found in our database."
        
        if any(w in query_lower for w in ["return", "refund", "return policy"]):
            # If user asked about a specific timeframe (e.g. 'in one month' or 'within 30 days'), give concise yes/no
            # Use a fast pre-check for common timeframe words to improve detection
            timeframe_indicators = ["in ", "within ", "after ", "day", "days", "week", "weeks", "month", "months", "-day"]
            if any(tok in query_lower for tok in timeframe_indicators):
                days = parse_timeframe(query_lower)
                if days is not None:
                    if days <= 7:
                        return "Yes — TechGear accepts returns within 7 days of purchase for a full refund."
                    else:
                        return (
                            "No — TechGear's standard return window is 7 days. Returns requested after 7 days are not eligible for the no-questions-asked refund; you can contact support@techgear.com for warranty or other options."
                        )

            # Otherwise, return the full policy when user asks generally
            return (
                "**Return Policy:**\n\n"
                "TechGear offers a 7-day no-questions-asked return policy. "
                "If you're not satisfied with your purchase, you can return it within 7 days for a full refund. "
                "Refunds are processed and credited back to your original payment method within 5-7 business days. "
                "All returned items must be in original condition with original packaging.\n\n"
                "For any questions, contact: support@techgear.com"
            )
        
        if any(w in query_lower for w in ["warranty", "how long", "extended"]):
            return (
                "**Warranty Information:**\n\n"
                "All TechGear products come with at least 1 year standard warranty covering manufacturing defects. "
                "Extended warranty options (2 years) are available for ₹1,999 on selected products. "
                "Warranty covers hardware defects but excludes accidental damage, liquid damage, or misuse. "
                "To claim warranty, contact support@techgear.com with proof of purchase and photos of the issue."
            )
        
        if any(w in query_lower for w in ["support", "contact", "hours", "available"]):
            return (
                "**Customer Support:**\n\n"
                "TechGear support is available Monday to Saturday, 9AM to 6PM IST. "
                "You can reach us at: support@techgear.com\n\n"
                "All inquiries are answered within 24 business hours."
            )
        
        # For product queries, retrieve chunks (with distances) and use Chroma's scores to pick top chunks
        raw = retriever(query, n_results=RETRIEVAL_TOP_K)
        if not raw:
            return "I couldn't find specific information. Please contact support at support@techgear.com or provide more details."

        # raw is list of (doc_text, doc_id, distance). Use distance to sort (lower is usually better depending on Chroma config).
        try:
            # Some Chroma setups return smaller-is-better distances, others return scores; normalize by sorting ascending
            sorted_by_score = sorted(raw, key=lambda x: (x[2] is None, x[2]))
            # Keep a small number of top chunks to reduce noise/cost
            top_k = min(3, len(sorted_by_score))
            selected_chunks = [doc for doc, _id, dist in sorted_by_score[:top_k]]
        except Exception:
            # Fallback: just take the documents in order
            selected_chunks = [doc for doc, _id, dist in raw]

        # Combine selected chunks into context
        context_text = "\n---\n".join(selected_chunks)

        # Further split combined chunks into individual product records (if data is structured that way)
        try:
            import re

            combined = context_text
            # Look for blocks that start with 'Product:' and end at the next 'Product:' or end of text
            product_blocks = re.findall(r"(Product:.*?)(?=\nProduct:|\Z)", combined, flags=re.S)
            if product_blocks:
                # If we have product-level blocks, first try a simple keyword match against the query
                try:
                    q_tokens = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
                    keyword_scores = []
                    for blk in product_blocks:
                        low = blk.lower()
                        score = sum(1 for tok in q_tokens if tok in low)
                        keyword_scores.append((score, blk))

                    keyword_scores.sort(key=lambda x: x[0], reverse=True)
                    if keyword_scores and keyword_scores[0][0] > 0:
                        # If any product block contains query tokens, choose the highest scoring one (and maybe second)
                        top_n = 1 if keyword_scores[0][0] > 1 else min(2, len(keyword_scores))
                        chosen = [blk for sc, blk in keyword_scores[:top_n]]
                        context_text = "\n---\n".join(chosen)
                    else:
                        # Fall back to embedding-based scoring if keywords don't match
                        if get_embedding_model is not None:
                            try:
                                emb = get_embedding_model()
                                prod_embs = emb.embed_documents(product_blocks)
                                try:
                                    q_emb
                                except NameError:
                                    q_emb = emb.embed_query(query)

                                def cosine(a, b):
                                    dot = sum(x * y for x, y in zip(a, b))
                                    na = math.sqrt(sum(x * x for x in a))
                                    nb = math.sqrt(sum(y * y for y in b))
                                    if na == 0 or nb == 0:
                                        return 0.0
                                    return dot / (na * nb)

                                scored = [(cosine(q_emb, pe), blk) for pe, blk in zip(prod_embs, product_blocks)]
                                scored.sort(key=lambda x: x[0], reverse=True)
                                top_n = min(2, len(scored))
                                chosen = [blk for sc, blk in scored[:top_n]]
                                context_text = "\n---\n".join(chosen)
                            except Exception as e:
                                print(f"⚠ Product-level scoring failed: {e}")
                except Exception:
                    pass
        except Exception:
            pass

        # Try using LangChain's Google LLM wrapper first (preferred), then fall back to direct client
        # Build a conversational prompt including recent history (if any)
        history_text = ""
        if history:
            # history is a list of dicts: {"role": "user|assistant", "content": str}
            msgs = []
            for m in history[-6:]:  # keep last few turns
                role = m.get("role", "user")
                content = m.get("content", "")
                if role == "user":
                    msgs.append(f"User: {content}")
                else:
                    msgs.append(f"Assistant: {content}")
            history_text = "\n".join(msgs) + "\n\n"

        prompt = (
            f"You are TechGear support assistant. Use the following conversation and product information to answer the user's query.\n\n"
            f"CONVERSATION HISTORY:\n{history_text}"
            f"PRODUCT INFORMATION:\n{context_text}\n\n"
            f"USER QUERY: {query}\n\n"
            f"INSTRUCTIONS:\n"
            f"1. Identify the single product that is MOST DIRECTLY relevant to the user's query and return only that product.\n"
            f"2. Provide product name, price, key features, and warranty in a short, bullet-like format.\n"
            f"3. If the user asked a follow-up question (e.g., about returns, warranty), answer concisely referencing the product when relevant.\n"
            f"4. If the user asked about policy/timeframes, answer directly (Yes/No) and provide one-sentence guidance.\n"
            f"5. Do NOT return unrelated products or long lists. Be concise.\n"
            f"6. If no relevant products found, say so clearly."
        )

        # Use Google Generative AI client directly for responses
        if API_KEY:
            try:
                # Use gemini-2.0-flash which is stable and available
                model = genai.GenerativeModel('gemini-2.0-flash')
                response = model.generate_content(prompt)
                if response and response.text:
                    return response.text
                else:
                    print("⚠ Empty response from LLM")
            except Exception as e:
                print(f"⚠ LLM generation failed: {e}")

        # Fallback: return context snippets if LLM not available
        snippet = context_text[:1500]
        return f"Based on our product catalog:\n{snippet}\n\n(For more details, contact support@techgear.com)"

    return rag_answer
