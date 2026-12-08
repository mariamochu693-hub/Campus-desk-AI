import os
from huggingface_hub import InferenceClient
import spaces
import json
import joblib
import gradio as gr
import numpy as np

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).parent

# Load trained models and source documents
classifier = joblib.load(BASE_DIR / "classifier.joblib")

retrieval_vectorizer = joblib.load(
    BASE_DIR / "retrieval_vectorizer.joblib"
)

with open(
    BASE_DIR / "retrieval_documents.json",
    "r",
    encoding="utf-8"
) as f:
    retrieval_documents = json.load(f)

# Separate passages and full notices
passages = [
    doc for doc in retrieval_documents
    if doc.get("source_type") == "Passage"
]

official_notices = {
    doc["document_id"]: doc
    for doc in retrieval_documents
    if doc.get("source_type") == "Official notice"
}

# Route each enquiry to its most relevant source document
SOURCE_BY_INTENT = {
    "eligibility": "MU-BURSARY-001",
    "deadline": "MU-BURSARY-007",
    "fees": "MU-BURSARY-008",
    "required_documents": "MU-BURSARY-003"
}

EXPANSIONS = {
    "eligibility": (
        "eligible who can apply full-time undergraduate "
        "student financial need qualification requirements"
    ),
    "deadline": (
        "application closing date revised deadline "
        "when applications close"
    ),
    "fees": (
        "application fee free payment receipt no charge"
    ),
    "required_documents": (
        "supporting documents student identification card "
        "academic result evidence of financial need"
    )
}

PIDGIN_EXPANSIONS = {
    "who fit apply": "who is eligible who can apply",
    "who fit get": "who qualifies who is eligible",
    "wetin be": "what is",
    "which documents": "required supporting documents",
    "i go pay": "do I have to pay application fee",
    "when dem go stop": "when is the application deadline"
}


def expand_query(question, intent):
    expanded = question.lower()

    for phrase, replacement in PIDGIN_EXPANSIONS.items():
        if phrase in expanded:
            expanded += " " + replacement

    expanded += " " + EXPANSIONS.get(intent, "")
    return expanded


def retrieve_evidence(question, intent):
    target_id = SOURCE_BY_INTENT.get(intent)

    # Search only passages belonging to the relevant source document
    candidates = [
        doc for doc in passages
        if doc.get("document_id") == target_id
    ]

    if not candidates:
        return None, None, 0.0

    expanded_query = expand_query(question, intent)

    query_vector = retrieval_vectorizer.transform(
        [expanded_query]
    )

    candidate_texts = [
        doc.get("text", "")
        for doc in candidates
    ]

    candidate_matrix = retrieval_vectorizer.transform(
        candidate_texts
    )

    scores = cosine_similarity(
        query_vector,
        candidate_matrix
    ).flatten()

    # Prefer the most useful evidence for each intent
    boosts = {
        "eligibility": ["eligible", "full-time undergraduate"],
        "deadline": ["revised application deadline"],
        "fees": ["application fee", "free"],
        "required_documents": [
            "valid student identification",
            "latest academic result",
            "evidence of financial need"
        ]
    }

    adjusted_scores = scores.copy()

    for i, doc in enumerate(candidates):
        content = doc.get("text", "").lower()

        for keyword in boosts.get(intent, []):
            if keyword in content:
                adjusted_scores[i] += 0.15

    best_index = int(np.argmax(adjusted_scores))

    return (
        candidates[best_index],
        official_notices.get(target_id),
        float(scores[best_index])
    )


def create_answer(intent, language):
    answers = {
        "English": {
            "eligibility": (
                "The bursary is available to eligible full-time "
                "undergraduate students who demonstrate financial need. "
                "Meeting the requirements does not guarantee an award; "
                "selection also depends on available funds."
            ),
            "deadline": (
                "The revised application deadline is **10 June 2027**. "
                "This replaces the original deadline of 14 June 2027."
            ),
            "fees": (
                "**No application fee is required.** Applying for the "
                "bursary is free, and you do not need an application "
                "payment receipt."
            ),
            "required_documents": (
                "You need the following three supporting documents:\n\n"
                "1. Valid student identification card.\n"
                "2. Latest academic result.\n"
                "3. Evidence of financial need."
            )
        },
        "Nigerian Pidgin": {
            "eligibility": (
                "The bursary na for eligible full-time undergraduate "
                "students wey get evidence say dem need financial support. "
                "But meeting the requirements no mean say you go "
                "automatically get the award."
            ),
            "deadline": (
                "The new deadline na **10 June 2027**. E replace the "
                "former deadline wey be 14 June 2027."
            ),
            "fees": (
                "**You no need to pay application fee.** Application "
                "na free, and you no need application payment receipt."
            ),
            "required_documents": (
                "You need these three documents:\n\n"
                "1. Valid student identification card.\n"
                "2. Your latest academic result.\n"
                "3. Evidence say you need financial support."
            )
        }
    }

    return answers[language].get(
        intent,
        "I could not find a suitable answer in the available notices."
    )


# ZeroGPU requires the Gradio event handler to be decorated.
@spaces.GPU(duration=10)
def respond(question, language):
    if not question or not question.strip():
        return "Please enter your question."

    intent = classifier.predict([question])[0]

    passage, notice, score = retrieve_evidence(
        question,
        intent
    )

    if passage is None or notice is None or score < 0.12:
        if language == "Nigerian Pidgin":
            return (
                "Sorry, I no fit find correct information for this "
                "question inside the available university notices."
            )

        return (
            "Sorry, I could not find reliable information about this "
            "question in the available university notices."
        )

    answer = create_answer(intent, language)

    title = notice.get("title", "University notice")
    doc_id = notice.get("document_id", "Unknown")
    issue_date = notice.get("issue_date", "Not specified")

    return (
        f"### Answer\n{answer}\n\n"
        f"---\n"
        f"**Source:** {title}\n\n"
        f"**Document ID:** `{doc_id}`\n\n"
        f"**Issue date:** {issue_date}"
    )

def transcribe_audio(audio_path):
    if audio_path is None:
        return "Please record your question first."

    try:
        token = os.environ.get("HF_TOKEN")

        if not token:
            return "Error: HF_TOKEN secret was not found."

        client = InferenceClient(
            provider="auto",
            token=token
        )

        result = client.automatic_speech_recognition(
            audio=audio_path,
            model="openai/whisper-large-v3"
        )

        return result.text

    except Exception as e:
        return f"Speech recognition error: {str(e)}"
# Gradio interface
with gr.Blocks() as demo:

    gr.Markdown(
        """
        # 🎓 CampusDesk AI
        ### Merandi University Student Enquiry Assistant
        Ask questions about bursary eligibility, application deadlines,
        required documents and application fees.
        Choose your preferred language below.
        """
    )

    language = gr.Dropdown(
        choices=["English", "Nigerian Pidgin"],
        value="English",
        label="Select your language"
    )

    # Voice input section
    gr.Markdown("### 🎤 Ask by Speaking")

    audio_input = gr.Audio(
        sources=["microphone"],
        type="filepath",
        label="Record your question"
    )

    transcribe_button = gr.Button(
        "Convert Speech to Text"
    )

    transcription = gr.Textbox(
        label="Recognised Question",
        placeholder="Your spoken question will appear here...",
        lines=2
    )

    transcribe_button.click(
        fn=transcribe_audio,
        inputs=audio_input,
        outputs=transcription
    )

    # Text input section
    question = gr.Textbox(
        label="Your question",
        placeholder="e.g. What documents do I need?",
        lines=2
    )

    submit = gr.Button(
        "Ask CampusDesk AI",
        variant="primary"
    )

    output = gr.Markdown(
        label="CampusDesk AI Response"
    )

    submit.click(
        fn=respond,
        inputs=[question, language],
        outputs=output
    )

    question.submit(
        fn=respond,
        inputs=[question, language],
        outputs=output
    )

    gr.Markdown(
        """
        ---
        *CampusDesk AI provides answers based on the university
        information available in its knowledge base.*
        """
    )


if __name__ == "__main__":
    demo.launch()
