
from modules.llm import get_llm


def summarise_documents(extracted_data):
    if not extracted_data:
        raise ValueError("No document content is available to summarise.")

    # Combine the text from all extracted document pages.
    document_text = "\n\n".join(
        f"Document: {item.get('source', 'Unknown document')}\n"
        f"Page: {item.get('page', 'Unknown')}\n"
        f"{item.get('content', '').strip()}"
        for item in extracted_data
        if item.get("content", "").strip()
    )

    if not document_text:
        raise ValueError("No readable document content was found.")

    prompt = f"""You are IntelliAssist AI, a document summarisation assistant.

Read the entire document provided below and produce a comprehensive summary.

Instructions:
1. Identify the overall purpose and main ideas.
2. Organise important information under suitable headings.
3. Preserve significant facts, figures, arguments and findings.
4. Include important conclusions and recommendations, if present.
5. Avoid unnecessary repetition.
6. Do not introduce information that is not in the document.
7. Use clear, structured and easy-to-understand language.

DOCUMENT:
{document_text}

SUMMARY:
"""

    llm = get_llm()
    response = llm.invoke(prompt)

    if isinstance(response.content, str):
        summary = response.content
    else:
        summary = "\n".join(
            block.get("text", "")
            for block in response.content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    if not summary.strip():
        raise ValueError("The AI could not generate a summary.")

    return summary.strip()
