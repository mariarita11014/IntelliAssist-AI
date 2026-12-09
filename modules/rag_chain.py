
from modules.llm import get_llm
import time


def prepare_prompt(question, vector_store, chat_history=None):
    chat_history = chat_history or []

    # Determine whether this is a follow-up question.
    retrieval_query = question

    follow_up_indicators = [
        "it", "its", "they", "them", "their",
        "this", "that", "these", "those",
        "there", "such", "why", "how about"
    ]

    words = question.lower().split()

    is_follow_up = (
        len(words) <= 6
        or any(
            word.strip("?,.!") in follow_up_indicators
            for word in words
        )
    )

    if is_follow_up:
        previous_user_questions = [
            message["content"]
            for message in chat_history
            if message["role"] == "user"
        ]

        if previous_user_questions:
            retrieval_query = (
                f"{previous_user_questions[-1]}\n"
                f"Follow-up question: {question}"
            )

    # Retrieve relevant document chunks.
    relevant_chunks = vector_store.similarity_search(
        retrieval_query, k=5
    )

    context_parts = []
    sources = []

    for index, chunk in enumerate(relevant_chunks, start=1):
        source = chunk.metadata.get("source", "Unknown source")
        page = chunk.metadata.get("page")
        page_info = f", Page {page}" if page is not None else ""

        context_parts.append(
            f"[{index}] Source: {source}{page_info}\n"
            f"Content: {chunk.page_content}"
        )

        sources.append({
            "citation": index,
            "source": source,
            "page": page
        })

    context = "\n\n".join(context_parts)

    history_text = "No previous conversation."

    if chat_history:
        history_text = "\n".join(
            f"{message['role'].capitalize()}: {message['content']}"
            for message in chat_history[-6:]
        )

    prompt = f"""You are IntelliAssist AI, a document-based AI assistant.

Answer the user's question using ONLY the supplied document context.

RULES:
1. Be accurate, clear, and concise.
2. Do NOT include inline citation markers such as [1], [2], or [3].
3. Use only information supported by the supplied document context.
4. Never invent facts or include unsupported claims.
5. Use conversation history to understand follow-up questions.
6. Previous AI responses are context, not documentary evidence.
7. If the document does not contain the answer, say so.
8. Ask for clarification if a reference is unclear.

CONVERSATION HISTORY:
{history_text}

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    return prompt, sources


def extract_response_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    return ""


def stream_answer(question, vector_store, chat_history=None):
    start_time = time.perf_counter()

    prompt, sources = prepare_prompt(
        question, vector_store, chat_history
    )

    prepared_time = time.perf_counter()
    print(
        f"Retrieval and prompt preparation: "
        f"{prepared_time - start_time:.2f} seconds"
    )

    llm = get_llm()

    def generate():
        request_start = time.perf_counter()
        first_text = True

        for chunk in llm.stream(prompt):
            text = extract_response_text(chunk.content)

            if text:
                if first_text:
                    elapsed = time.perf_counter() - request_start
                    print(
                        f"Gemini time to first text: {elapsed:.2f} seconds"
                    )
                    first_text = False

                yield text

    return generate(), sources


def answer_question(question, vector_store, chat_history=None):
    response_stream, sources = stream_answer(
        question, vector_store, chat_history
    )

    return {
        "answer": "".join(response_stream),
        "sources": sources
    }
